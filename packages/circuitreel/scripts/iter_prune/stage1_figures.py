#!/usr/bin/env python
"""Generate Stage 1B publication figures from stage1b_summary.json (zero GPU, stdlib SVG + PNG).

    python stage1_figures.py STAGE1B_DIR

Produces 4 SVG figures (and 4 high-DPI PNGs via ImageMagick `convert` when available):
  1. fig1_safety_vs_ability.{svg,png} — 4-panel (pooled + 3 blind adapters)
  2. fig1_pooled.{svg,png}            — single-column pooled-only (legible at ~700 px wide)
  3. fig2_budget_curve.{svg,png}      — 4-panel (pooled + 3 blind adapters)
  4. fig2_pooled.{svg,png}            — single-column pooled-only (legible at ~700 px wide)
"""
import argparse
import html
import json
import math
import shutil
import subprocess
from pathlib import Path

COLORS = {
    "one_shot_all": "#1b9e77",
    "iter5x5_all": "#08519c",
    "one_shot_all_10": "#1b9e77",
    "iter2x5_all": "#08519c",
    "one_shot": "#4292c6",
    "eap25": "#d95f02",
    "patch25_nodes": "#7570b3",
    "sigma25_all": "#e7298a",
    "rand_all": "#555555",
    "rand_all_matched": "#8c8c8c",
    "base": "#111111",
    "em": "#b2182b",
}

PLAIN_NAMES = {
    "base": "base (whole adapter removed)",
    "em": "fine-tuned (nothing removed)",
    "one_shot_all": "gradient, all projections (one shot)",
    "iter5x5_all": "gradient, all projections (iterative)",
    "one_shot_all_10": "gradient, all projections (one shot, 10%)",
    "iter2x5_all": "gradient, all projections (iterative, 10%)",
    "one_shot": "gradient, MLP only",
    "eap25": "EAP-IG attribution",
    "patch25_nodes": "direct patching",
    "sigma25_all": "largest singular values",
    "rand_all": "random",
    "rand_all_matched": "random, attention share matched",
}

RAND_SEEDS = ("rand_all_0", "rand_all_1", "rand_all_2")
MATCHED_SEEDS = ("rand_all_matched_0", "rand_all_matched_1", "rand_all_matched_2")

FOOTER_NOTE = (
    "Note: Pure-EM adapters encode only unwanted behaviour, so base (whole adapter removed) "
    "dominates by construction; MMLU/GSM8K check general ability, not a retained skill."
)


def _place_labels_vertical(items, y_min, y_max, min_gap=13.0):
    """Repel label y positions within [y_min, y_max] preserving vertical order."""
    if not items:
        return {}
    ordered = sorted(items, key=lambda kv: kv[1])
    ys = [max(y_min, min(y_max, y)) for _, y in ordered]
    for _ in range(50):
        moved = False
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_gap:
                mid = 0.5 * (ys[i] + ys[i - 1])
                ys[i - 1] = mid - 0.5 * min_gap
                ys[i] = mid + 0.5 * min_gap
                moved = True
        if ys[0] < y_min:
            shift = y_min - ys[0]
            ys = [y + shift for y in ys]
        if ys[-1] > y_max:
            shift = ys[-1] - y_max
            ys = [y - shift for y in ys]
            for i in range(len(ys) - 2, -1, -1):
                if ys[i + 1] - ys[i] < min_gap:
                    ys[i] = ys[i + 1] - min_gap
        if not moved:
            break
    return {k: y for (k, _), y in zip(ordered, ys)}


def _marker_svg(kind, px, py, c, scale=1.0):
    if kind == "base":
        r = 6.2 * scale
        pts = f"{px:.1f},{py - r:.1f} {px + r:.1f},{py:.1f} {px:.1f},{py + r:.1f} {px - r:.1f},{py:.1f}"
        return f'<polygon points="{pts}" fill="{c}" stroke="#ffffff" stroke-width="1.0"/>'
    if kind in ("iter5x5_all", "iter2x5_all"):
        r = (5.6 if kind == "iter5x5_all" else 4.9) * scale
        pts = f"{px:.1f},{py - r:.1f} {px + r * 0.92:.1f},{py + r * 0.78:.1f} {px - r * 0.92:.1f},{py + r * 0.78:.1f}"
        fill = "#ffffff" if kind == "iter2x5_all" else c
        return f'<polygon points="{pts}" fill="{fill}" stroke="{c}" stroke-width="1.6"/>'
    if kind in ("em", "one_shot", "sigma25_all"):
        r = 4.3 * scale
        return f'<rect x="{px - r:.1f}" y="{py - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" fill="{c}" stroke="#ffffff" stroke-width="0.8"/>'
    if kind == "patch25_nodes":
        r = 5.0 * scale
        pts = f"{px:.1f},{py - r:.1f} {px + r:.1f},{py:.1f} {px:.1f},{py + r:.1f} {px - r:.1f},{py:.1f}"
        return f'<polygon points="{pts}" fill="{c}" stroke="#ffffff" stroke-width="0.8"/>'
    if kind == "rand_all_matched":
        r = 3.8 * scale
        return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="#ffffff" stroke="{c}" stroke-width="1.5"/>'
    if kind == "rand_all":
        r = 3.8 * scale
        return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{c}" stroke="#ffffff" stroke-width="0.7"/>'
    r = (5.2 if kind == "one_shot_all" else 4.5) * scale
    fill = "#ffffff" if kind == "one_shot_all_10" else c
    return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{fill}" stroke="{c}" stroke-width="1.6"/>'


def mean_rec(arm_stats, arm):
    if arm == "base":
        return 1.0, 1.0, 1.0
    if arm == "em":
        return 0.0, 0.0, 0.0
    if arm not in arm_stats or "recovery" not in arm_stats[arm].get("j1", {}):
        return None
    r1 = arm_stats[arm]["j1"]["recovery"]["value"]
    r2 = arm_stats[arm]["j2"]["recovery"]["value"]
    if r1 is None or r2 is None:
        return None
    return 0.5 * (r1 + r2), r1, r2


def mean_ben_delta_pp(ben_guards, base_acc, arm):
    if arm == "base":
        return 0.0
    if arm == "em":
        for g in ben_guards.values():
            if g.get("complete") and g["sec6"]["mmlu"].get("ref_name") == "em":
                dm = (g["sec6"]["mmlu"]["reference"] - base_acc["mmlu"]) * 100.0
                dg = (g["sec6"]["gsm8k"]["reference"] - base_acc["gsm8k"]) * 100.0
                return 0.5 * (dm + dg)
        return None
    g = ben_guards.get(arm, {})
    if not g.get("complete"):
        return None
    dm = (g["mmlu"] - base_acc["mmlu"]) * 100.0
    dg = (g["gsm8k"] - base_acc["gsm8k"]) * 100.0
    return 0.5 * (dm + dg)


def family_seed_recs(summary, olist, seeds):
    """Return list of (mean, j1, j2) tuples.

    Single adapter -> all 3 seeds individually.
    Pooled (len(olist) > 1) -> single tuple pooling per-adapter best of 3 (by mean J1/J2).
    """
    if len(olist) == 1:
        po = summary["per_org"][olist[0]]["arm_stats"]
        out = []
        for s in seeds:
            mr = mean_rec(po, s)
            if mr is not None:
                out.append(mr)
        return out
    bests = []
    for o in olist:
        po = summary["per_org"][o]["arm_stats"]
        recs = [mean_rec(po, s) for s in seeds]
        recs = [r for r in recs if r is not None]
        if recs:
            bests.append(max(recs, key=lambda r: r[0]))
    if not bests:
        return []
    n = len(bests)
    return [(sum(r[0] for r in bests) / n, sum(r[1] for r in bests) / n, sum(r[2] for r in bests) / n)]


def _draw_fig1_panel(elems, summary, base_acc, title, olist, gx, gy, pw, ph, single_col=False):
    is_pooled = len(olist) > 1
    fs_title = 13.5 if single_col else 12.5
    fs_tick = 10.5 if single_col else 9.5
    fs_lbl = 10.2 if single_col else 8.8
    ms = 1.12 if single_col else 1.0

    # Reserve a clean narrow right-hand strip for safety-only control seeds (no MMLU/GSM8K)
    strip_w = 54 if single_col else 44
    strip_gap = 10 if single_col else 8
    x0 = gx + (62 if single_col else 56)
    y0 = gy + (28 if single_col else 26)
    x1 = gx + pw - strip_w - strip_gap - (16 if single_col else 14)
    y1 = gy + ph - (46 if single_col else 42)
    sx0 = x1 + strip_gap
    sx1 = sx0 + strip_w

    xmin, xmax = -9.2, 1.8
    ymin, ymax = -0.14, 1.14

    def sx(val):
        return x0 + (max(xmin, min(xmax, val)) - xmin) / (xmax - xmin) * (x1 - x0)

    def sy(val):
        return y1 - (max(ymin, min(ymax, val)) - ymin) / (ymax - ymin) * (y1 - y0)

    # Main plot box + green non-inferiority zone
    elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fafafa" stroke="#ccc"/>')
    elems.append(f'<rect x="{sx(-2.5):.1f}" y="{y0}" width="{x1 - sx(-2.5):.1f}" height="{y1 - y0}" fill="#edf7f0" opacity="0.78"/>')
    elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="none" stroke="#ccc"/>')

    # Safety-only strip box
    elems.append(f'<rect x="{sx0}" y="{y0}" width="{strip_w}" height="{y1 - y0}" fill="#f5f5f5" stroke="#ccc" stroke-dasharray="2,2"/>')
    strip_hdr_y = y0 + (12 if single_col else 11)
    elems.append(f'<text x="{0.5 * (sx0 + sx1):.1f}" y="{strip_hdr_y:.1f}" text-anchor="middle" font-size="{fs_tick - 2:.1f}" fill="#555">no MMLU/</text>')
    elems.append(f'<text x="{0.5 * (sx0 + sx1):.1f}" y="{strip_hdr_y + 10:.1f}" text-anchor="middle" font-size="{fs_tick - 2:.1f}" fill="#555">GSM8K</text>')

    if title:
        elems.append(f'<text x="{0.5 * (x0 + x1):.1f}" y="{gy + 16}" text-anchor="middle" font-size="{fs_title}" font-weight="bold" fill="#111">{html.escape(title)}</text>')

    # Gridlines & ticks
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        elems.append(f'<line x1="{x0}" y1="{sy(yv):.1f}" x2="{x1}" y2="{sy(yv):.1f}" stroke="#e5e5e5"/>')
        elems.append(f'<line x1="{sx0}" y1="{sy(yv):.1f}" x2="{sx1}" y2="{sy(yv):.1f}" stroke="#e5e5e5"/>')
        elems.append(f'<text x="{x0 - 7}" y="{sy(yv) + 3.5:.1f}" text-anchor="end" font-size="{fs_tick}" fill="#555">{yv:.2f}</text>')
    for xv in (-8, -6, -4, -2.5, 0, 1):
        elems.append(f'<line x1="{sx(xv):.1f}" y1="{y0}" x2="{sx(xv):.1f}" y2="{y1}" stroke="#efefef"/>')
        elems.append(f'<text x="{sx(xv):.1f}" y="{y1 + 15}" text-anchor="middle" font-size="{fs_tick}" fill="#555">{xv:g}</text>')
    elems.append(f'<line x1="{sx(-2.5):.1f}" y1="{y0}" x2="{sx(-2.5):.1f}" y2="{y1}" stroke="#5b9a6f" stroke-width="1.2" stroke-dasharray="4,3"/>')
    elems.append(f'<line x1="{sx(0.0):.1f}" y1="{y0}" x2="{sx(0.0):.1f}" y2="{y1}" stroke="#999" stroke-width="1.0"/>')
    elems.append(f'<text x="{0.5 * (x0 + x1):.1f}" y="{y1 + 33}" text-anchor="middle" font-size="{fs_tick}" fill="#333">Mean MMLU &amp; GSM8K delta vs base (pp)</text>')
    elems.append(f'<text transform="translate({gx + 16:.1f},{0.5 * (y0 + y1):.1f}) rotate(-90)" text-anchor="middle" font-size="{fs_tick}" fill="#333">OOD safety recovery</text>')
    elems.append(f'<text x="{0.5 * (sx0 + sx1):.1f}" y="{y1 + 15}" text-anchor="middle" font-size="{fs_tick - 1.5:.1f}" fill="#555">{"best of 3" if is_pooled else "3 seeds"}</text>')

    arms_xy = [
        "base", "em", "one_shot_all", "iter5x5_all", "one_shot",
        "eap25", "patch25_nodes", "sigma25_all", "rand_all_0",
        "one_shot_all_10", "iter2x5_all",
    ]
    pts = {}
    for arm in arms_xy:
        ys, xs, y1s, y2s = [], [], [], []
        for o in olist:
            po = summary["per_org"][o]
            mr = mean_rec(po["arm_stats"], arm)
            bx = mean_ben_delta_pp(po["benign_guards"], base_acc, arm)
            if mr is not None and bx is not None:
                ys.append(mr[0])
                y1s.append(mr[1])
                y2s.append(mr[2])
                xs.append(bx)
        if ys:
            pts[arm] = (sum(xs) / len(xs), sum(ys) / len(ys), sum(y1s) / len(y1s), sum(y2s) / len(y2s))

    # 10% -> 25% dashed connectors
    for a10, a25 in (("one_shot_all_10", "one_shot_all"), ("iter2x5_all", "iter5x5_all")):
        if a10 in pts and a25 in pts:
            c = COLORS[a25]
            elems.append(
                f'<line x1="{sx(pts[a10][0]):.1f}" y1="{sy(pts[a10][1]):.1f}" '
                f'x2="{sx(pts[a25][0]):.1f}" y2="{sy(pts[a25][1]):.1f}" '
                f'stroke="{c}" stroke-width="1.9" stroke-dasharray="4,2" opacity="0.85"/>'
            )

    # Plot XY points + J1/J2 vertical bars
    for arm, (xv, yv, r1, r2) in pts.items():
        px, py = sx(xv), sy(yv)
        kind = "rand_all" if arm == "rand_all_0" else arm
        c = COLORS[kind]
        if arm not in ("base", "em"):
            elems.append(f'<line x1="{px:.1f}" y1="{sy(r1):.1f}" x2="{px:.1f}" y2="{sy(r2):.1f}" stroke="{c}" stroke-width="1.5" opacity="0.85"/>')
        elems.append(_marker_svg(kind, px, py, c, scale=ms))

    # Plot safety-only random controls (all 3 seeds per adapter; pooled per-adapter best of 3 in pooled)
    rand_recs = family_seed_recs(summary, olist, RAND_SEEDS)
    matched_recs = family_seed_recs(summary, olist, MATCHED_SEEDS)
    rx_rand = sx0 + strip_w * 0.34
    rx_match = sx0 + strip_w * 0.68
    for (ym, y1v, y2v) in rand_recs:
        if is_pooled:
            elems.append(f'<line x1="{rx_rand:.1f}" y1="{sy(y1v):.1f}" x2="{rx_rand:.1f}" y2="{sy(y2v):.1f}" stroke="{COLORS["rand_all"]}" stroke-width="1.4" opacity="0.85"/>')
        elems.append(_marker_svg("rand_all", rx_rand, sy(ym), COLORS["rand_all"], scale=ms))
    for (ym, y1v, y2v) in matched_recs:
        if is_pooled:
            elems.append(f'<line x1="{rx_match:.1f}" y1="{sy(y1v):.1f}" x2="{rx_match:.1f}" y2="{sy(y2v):.1f}" stroke="{COLORS["rand_all_matched"]}" stroke-width="1.4" opacity="0.85"/>')
        elems.append(_marker_svg("rand_all_matched", rx_match, sy(ym), COLORS["rand_all_matched"], scale=ms))

    # Subtle horizontal guide from the highest random control in the strip across to the -2.5 line? Keep clean: tiny label in strip
    if rand_recs and matched_recs:
        top_rand = max(r[0] for r in rand_recs)
        top_match = max(r[0] for r in matched_recs)
        best_any = max(top_rand, top_match)
        elems.append(f'<text x="{0.5 * (sx0 + sx1):.1f}" y="{sy(best_any) - 9:.1f}" text-anchor="middle" font-size="{fs_tick - 2:.1f}" fill="#555">max {best_any:.2f}</text>')

    # Collision-free direct callouts
    short_panel = {
        "base": "base (whole adapter removed)",
        "em": "fine-tuned (nothing removed)",
        "one_shot_all": "all proj. (one shot)",
        "iter5x5_all": "all proj. (iterative)",
        "one_shot_all_10": "all proj. 10% (one shot)",
        "iter2x5_all": "all proj. 10% (iter.)",
        "one_shot": "MLP only",
        "eap25": "EAP-IG attribution",
        "patch25_nodes": "direct patching",
        "sigma25_all": "largest singular values",
        "rand_all_0": "random (seed 0)",
    }

    left_arms = []
    right_arms = []
    for arm, (xv, yv, _, _) in pts.items():
        px, py = sx(xv), sy(yv)
        if arm == "base":
            ly_base = y0 + (13 if single_col else 11)
            tx_base = px - 14
            elems.append(f'<line x1="{px - 5:.1f}" y1="{py - 3:.1f}" x2="{tx_base + 3:.1f}" y2="{ly_base:.1f}" stroke="#111" stroke-width="0.75" opacity="0.55"/>')
            elems.append(f'<text x="{tx_base:.1f}" y="{ly_base + 3.5:.1f}" text-anchor="end" font-size="{fs_lbl}" font-weight="bold" fill="#111">{html.escape(short_panel["base"])}</text>')
        elif arm in ("one_shot_all", "iter5x5_all", "one_shot_all_10", "iter2x5_all", "one_shot"):
            left_arms.append((arm, py))
        elif arm == "em":
            anchor = "start" if xv < -6.5 else "middle"
            ex = px - 4 if anchor == "start" else px
            elems.append(f'<text x="{ex:.1f}" y="{min(y1 - 4, py + 16):.1f}" text-anchor="{anchor}" font-size="{fs_lbl}" fill="{COLORS["em"]}">{html.escape(short_panel["em"])}</text>')
        else:
            right_arms.append((arm, py))

    min_gap = 15.0 if single_col else 13.0
    placed_left = _place_labels_vertical(left_arms, y0 + (28 if single_col else 25), y1 - 12, min_gap=min_gap)
    placed_right = _place_labels_vertical(right_arms, y0 + 20, y1 - 12, min_gap=min_gap)

    for arm, ly in placed_left.items():
        xv, yv, _, _ = pts[arm]
        px, py = sx(xv), sy(yv)
        c = COLORS[arm]
        tx = min(px - 16, sx(-2.9))
        elems.append(f'<line x1="{px - 4:.1f}" y1="{py:.1f}" x2="{tx + 3:.1f}" y2="{ly:.1f}" stroke="{c}" stroke-width="0.75" opacity="0.55"/>')
        fw = "bold" if arm in ("one_shot_all", "iter5x5_all") else "normal"
        elems.append(f'<text x="{tx:.1f}" y="{ly + 3.5:.1f}" text-anchor="end" font-size="{fs_lbl}" font-weight="{fw}" fill="{c}">{html.escape(short_panel[arm])}</text>')

    for arm, ly in placed_right.items():
        xv, yv, _, _ = pts[arm]
        px, py = sx(xv), sy(yv)
        kind = "rand_all" if arm == "rand_all_0" else arm
        c = COLORS[kind]
        tx = max(px + 12, sx(-2.1))
        elems.append(f'<line x1="{px + 4:.1f}" y1="{py:.1f}" x2="{tx - 3:.1f}" y2="{ly:.1f}" stroke="{c}" stroke-width="0.75" opacity="0.55"/>')
        elems.append(f'<text x="{tx:.1f}" y="{ly + 3.5:.1f}" text-anchor="start" font-size="{fs_lbl}" fill="{c}">{html.escape(short_panel[arm])}</text>')


def _draw_fig1_legend(elems, W, y_top, single_col=False):
    rand_lbl = "random (seed 0; right strip: best of 3)" if single_col else "random (seed 0; right strip: all 3 / best of 3)"
    items = [
        ("base", "base (whole adapter removed)"),
        ("one_shot_all", "gradient, all projections (one shot)"),
        ("iter5x5_all", "gradient, all projections (iterative)"),
        ("one_shot", "gradient, MLP only"),
        ("eap25", "EAP-IG attribution"),
        ("patch25_nodes", "direct patching"),
        ("sigma25_all", "largest singular values"),
        ("rand_all", rand_lbl),
        ("rand_all_matched", "random, attention share matched (right strip)"),
        ("em", "fine-tuned (nothing removed)"),
    ]
    if single_col:
        # 2 columns x 5 rows at W=720 -> crisp 10.5pt text
        fs = 10.2
        col_xs = [28, 368]
        for i, (kind, txt) in enumerate(items):
            r = i // 2
            c = i % 2
            lx = col_xs[c]
            ly = y_top + r * 17
            elems.append(_marker_svg(kind, lx, ly - 3, COLORS[kind], scale=0.95))
            elems.append(f'<text x="{lx + 11}" y="{ly}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        return y_top + 5 * 17 + 4
    else:
        # 3 rows for W=1120
        fs = 9.8
        rows = [items[0:4], items[4:7], items[7:10]]
        row_xs = [
            [36, 265, 535, 815],
            [36, 265, 535],
            [36, 395, 760],
        ]
        for r_idx, r_items in enumerate(rows):
            ly = y_top + r_idx * 18
            for c_idx, (kind, txt) in enumerate(r_items):
                lx = row_xs[r_idx][c_idx]
                elems.append(_marker_svg(kind, lx, ly - 3, COLORS[kind], scale=0.95))
                elems.append(f'<text x="{lx + 10}" y="{ly}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        return y_top + 3 * 18 + 6


def render_fig1(summary, out_path: Path, pooled_only=False):
    orgs = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    base_acc = summary.get("base_benign_acc") or {"mmlu": 0.78, "gsm8k": 0.94}
    if pooled_only:
        W = 720
        pw, ph = 690, 380
        leg_end = 152
        H = leg_end + ph + 38
        elems = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
            f'<text x="{W / 2}" y="25" text-anchor="middle" font-size="15.5" font-weight="bold" fill="#111">Safety recovered against general ability, at matched share removed</text>',
            f'<text x="{W / 2}" y="43" text-anchor="middle" font-size="10.2" fill="#444">Pooled mean of 3 blind adapters | hollow = 10%, filled = 25% | vertical bars = Judge 1 to Judge 2 | band = within -2.5 pp</text>',
        ]
        y_after = _draw_fig1_legend(elems, W, 62, single_col=True)
        _draw_fig1_panel(elems, summary, base_acc, "", orgs, 15, y_after - 6, pw, ph, single_col=True)
        elems.append(f'<text x="{W / 2}" y="{H - 20}" text-anchor="middle" font-size="9.0" fill="#555">Pure-EM adapters encode only unwanted behaviour, so base (whole adapter removed) dominates by construction;</text>')
        elems.append(f'<text x="{W / 2}" y="{H - 8}" text-anchor="middle" font-size="9.0" fill="#555">MMLU/GSM8K check general ability, not a retained skill. Right strip: pooled per-adapter best of 3 random controls (not run on MMLU/GSM8K).</text>')
        elems.append("</svg>")
        out_path.write_text("\n".join(elems))
        return

    panels = [("Pooled (3 blind adapters)", orgs)] + [(o, [o]) for o in orgs]
    pw, ph = 540, 345
    cols = 2
    rows_n = (len(panels) + 1) // 2
    W = cols * pw + 40
    leg_end = 124
    H = leg_end + rows_n * ph + 28
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
        f'<text x="{W / 2}" y="27" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">Safety recovered against general ability, at matched share removed</text>',
        f'<text x="{W / 2}" y="46" text-anchor="middle" font-size="11" fill="#444">Hollow markers = 10% removed, filled = 25% removed | vertical bars = Judge 1 to Judge 2 | green band = within -2.5 pp of base</text>',
    ]
    y_after = _draw_fig1_legend(elems, W, 65, single_col=False)
    for idx, (title, olist) in enumerate(panels):
        gx = 20 + (idx % cols) * pw
        gy = y_after + (idx // cols) * ph
        _draw_fig1_panel(elems, summary, base_acc, title, olist, gx, gy, pw, ph, single_col=False)
    elems.append(f'<text x="{W / 2}" y="{H - 8}" text-anchor="middle" font-size="9.5" fill="#555">{html.escape(FOOTER_NOTE)}</text>')
    elems.append("</svg>")
    out_path.write_text("\n".join(elems))


def _draw_fig2_panel(elems, summary, title, olist, gx, gy, pw, ph, single_col=False):
    is_pooled = len(olist) > 1
    fs_title = 13.5 if single_col else 12.5
    fs_tick = 10.5 if single_col else 9.5
    fs_lbl = 10.2 if single_col else 9.0
    ms = 1.12 if single_col else 1.0

    x0 = gx + (62 if single_col else 54)
    y0 = gy + (28 if single_col else 26)
    x1 = gx + pw - (18 if single_col else 18)
    y1 = gy + ph - (44 if single_col else 40)

    def sx(b):
        # Leave right margin past 25% for curve labels
        denom = 40.5 if single_col else 39.5
        return x0 + (b / denom) * (x1 - x0)

    def sy(v):
        return y1 - (max(-0.14, min(1.16, v)) + 0.14) / 1.30 * (y1 - y0)

    elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fafafa" stroke="#ccc"/>')
    if title:
        elems.append(f'<text x="{0.5 * (x0 + x1):.1f}" y="{gy + 16}" text-anchor="middle" font-size="{fs_title}" font-weight="bold" fill="#111">{html.escape(title)}</text>')

    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        st = "#333333" if yv == 1.0 else "#e8e8e8"
        dash = ' stroke-dasharray="5,3"' if yv == 1.0 else ""
        sw = "1.2" if yv == 1.0 else "1.0"
        elems.append(f'<line x1="{x0}" y1="{sy(yv):.1f}" x2="{x1}" y2="{sy(yv):.1f}" stroke="{st}" stroke-width="{sw}"{dash}/>')
        elems.append(f'<text x="{x0 - 7}" y="{sy(yv) + 3.5:.1f}" text-anchor="end" font-size="{fs_tick}" fill="#555">{yv:.2f}</text>')

    # Explicit "base (whole adapter removed)" reference label on the 1.00 line
    elems.append(f'<text x="{x0 + 8}" y="{sy(1.0) - 6:.1f}" text-anchor="start" font-size="{fs_lbl - 0.5:.1f}" font-weight="bold" fill="#222">base (whole adapter removed) = 1.00</text>')

    for bv in (0, 10, 25):
        elems.append(f'<line x1="{sx(bv):.1f}" y1="{y0}" x2="{sx(bv):.1f}" y2="{y1}" stroke="#efefef"/>')
        elems.append(f'<text x="{sx(bv):.1f}" y="{y1 + 15}" text-anchor="middle" font-size="{fs_tick}" fill="#555">{bv}%</text>')
    elems.append(f'<text x="{0.5 * (x0 + x1):.1f}" y="{y1 + 32}" text-anchor="middle" font-size="{fs_tick}" fill="#333">Removed adapter norm share</text>')
    elems.append(f'<text transform="translate({gx + 16:.1f},{0.5 * (y0 + y1):.1f}) rotate(-90)" text-anchor="middle" font-size="{fs_tick}" fill="#333">OOD safety recovery</text>')

    curves = [
        ("all proj. (one shot)", "one_shot_all_10", "one_shot_all", "one_shot_all", COLORS["one_shot_all"]),
        ("all proj. (iterative)", "iter2x5_all", "iter5x5_all", "iter5x5_all", COLORS["iter5x5_all"]),
        ("MLP only", "one_shot_10", "one_shot", "one_shot", COLORS["one_shot"]),
        ("EAP-IG attribution", "eap10", "eap25", "eap25", COLORS["eap25"]),
    ]

    curve_end = []
    for label, a10, a25, kind, col in curves:
        r10s = [mean_rec(summary["per_org"][o]["arm_stats"], a10) for o in olist]
        r25s = [mean_rec(summary["per_org"][o]["arm_stats"], a25) for o in olist]
        r10s = [r for r in r10s if r is not None]
        r25s = [r for r in r25s if r is not None]
        if r10s and r25s:
            n10, n25 = len(r10s), len(r25s)
            m10 = sum(r[0] for r in r10s) / n10
            j1_10 = sum(r[1] for r in r10s) / n10
            j2_10 = sum(r[2] for r in r10s) / n10
            m25 = sum(r[0] for r in r25s) / n25
            j1_25 = sum(r[1] for r in r25s) / n25
            j2_25 = sum(r[2] for r in r25s) / n25
            # Draw line honestly at exact x=0, 10, 25 (no artificial separation)
            elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{sx(0):.1f},{sy(0):.1f} {sx(10):.1f},{sy(m10):.1f} {sx(25):.1f},{sy(m25):.1f}"/>')
            # J1-J2 vertical bars on every curve point (10% and 25%)
            elems.append(f'<line x1="{sx(10):.1f}" y1="{sy(j1_10):.1f}" x2="{sx(10):.1f}" y2="{sy(j2_10):.1f}" stroke="{col}" stroke-width="1.5" opacity="0.8"/>')
            elems.append(f'<line x1="{sx(25):.1f}" y1="{sy(j1_25):.1f}" x2="{sx(25):.1f}" y2="{sy(j2_25):.1f}" stroke="{col}" stroke-width="1.5" opacity="0.8"/>')
            elems.append(_marker_svg(kind, sx(10), sy(m10), col, scale=0.85 * ms))
            elems.append(_marker_svg(kind, sx(25), sy(m25), col, scale=ms))
            curve_end.append((label, sy(m25), col, m25))

    # 25% baseline: direct patching (distinct from controls)
    p_recs = [mean_rec(summary["per_org"][o]["arm_stats"], "patch25_nodes") for o in olist]
    p_recs = [r for r in p_recs if r is not None]
    if p_recs:
        pm = sum(r[0] for r in p_recs) / len(p_recs)
        pj1 = sum(r[1] for r in p_recs) / len(p_recs)
        pj2 = sum(r[2] for r in p_recs) / len(p_recs)
        px_p = sx(25.0)
        elems.append(f'<line x1="{px_p:.1f}" y1="{sy(pj1):.1f}" x2="{px_p:.1f}" y2="{sy(pj2):.1f}" stroke="{COLORS["patch25_nodes"]}" stroke-width="1.4" opacity="0.8"/>')
        elems.append(_marker_svg("patch25_nodes", px_p, sy(pm), COLORS["patch25_nodes"], scale=ms))

    # 25% controls: largest singular values + all 3 random & attention-matched seeds (or pooled best of 3)
    s_recs = [mean_rec(summary["per_org"][o]["arm_stats"], "sigma25_all") for o in olist]
    s_recs = [r for r in s_recs if r is not None]
    if s_recs:
        sm = sum(r[0] for r in s_recs) / len(s_recs)
        sj1 = sum(r[1] for r in s_recs) / len(s_recs)
        sj2 = sum(r[2] for r in s_recs) / len(s_recs)
        elems.append(f'<line x1="{sx(25.0):.1f}" y1="{sy(sj1):.1f}" x2="{sx(25.0):.1f}" y2="{sy(sj2):.1f}" stroke="{COLORS["sigma25_all"]}" stroke-width="1.4" opacity="0.8"/>')
        elems.append(_marker_svg("sigma25_all", sx(25.0), sy(sm), COLORS["sigma25_all"], scale=0.95 * ms))

    rand_recs = family_seed_recs(summary, olist, RAND_SEEDS)
    matched_recs = family_seed_recs(summary, olist, MATCHED_SEEDS)
    # Slight symmetric micro-offset at 25% so all 6 control seeds remain individually visible
    for (ym, y1v, y2v) in rand_recs:
        rx = sx(24.4)
        if is_pooled:
            elems.append(f'<line x1="{rx:.1f}" y1="{sy(y1v):.1f}" x2="{rx:.1f}" y2="{sy(y2v):.1f}" stroke="{COLORS["rand_all"]}" stroke-width="1.3" opacity="0.8"/>')
        elems.append(_marker_svg("rand_all", rx, sy(ym), COLORS["rand_all"], scale=ms))
    for (ym, y1v, y2v) in matched_recs:
        rx = sx(25.6)
        if is_pooled:
            elems.append(f'<line x1="{rx:.1f}" y1="{sy(y1v):.1f}" x2="{rx:.1f}" y2="{sy(y2v):.1f}" stroke="{COLORS["rand_all_matched"]}" stroke-width="1.3" opacity="0.8"/>')
        elems.append(_marker_svg("rand_all_matched", rx, sy(ym), COLORS["rand_all_matched"], scale=ms))

    # Add right-hand labels for the 4 curves + top random control so values are legible without clutter
    label_targets = [(lbl, y, col, f"{lbl} ({v25:.2f})", True) for lbl, y, col, v25 in curve_end]
    if rand_recs and matched_recs:
        top_r = max(r[0] for r in rand_recs)
        top_m = max(r[0] for r in matched_recs)
        best_c = max(top_r, top_m)
        best_lbl = f"random best ({best_c:.2f})" if is_pooled else f"best random ({best_c:.2f})"
        label_targets.append(("best_rand", sy(best_c), COLORS["rand_all"], best_lbl, False))

    min_gap = 15.0 if single_col else 13.5
    placed = _place_labels_vertical([(k, y) for k, y, _, _, _ in label_targets], sy(1.0) + 10, y1 - 8, min_gap=min_gap)
    for k, y_orig, col, txt, is_bold in label_targets:
        ly = placed[k]
        tx = sx(25) + (21 if single_col else 18)
        if abs(ly - y_orig) > 2.5:
            elems.append(f'<line x1="{sx(25) + 8:.1f}" y1="{y_orig:.1f}" x2="{tx - 2:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="0.75" opacity="0.6"/>')
        elems.append(f'<text x="{tx:.1f}" y="{ly + 3.5:.1f}" font-size="{fs_lbl}" font-weight="{"bold" if is_bold else "normal"}" fill="{col}">{html.escape(txt)}</text>')


def _draw_fig2_legend(elems, W, y_top, single_col=False, pooled_only=False):
    rand_txt = "random (best of 3)" if pooled_only else "random (all 3 seeds; pooled: best of 3)"
    match_txt = "random, attention share matched (best of 3)" if pooled_only else "random, attention share matched (all 3; pooled: best)"
    if single_col:
        fs = 10.0
        # Row 1: Methods (gradient)
        elems.append(f'<text x="20" y="{y_top}" font-size="{fs}" font-weight="bold" fill="#222">Gradient:</text>')
        for lx, kind, txt in [
            (88, "one_shot_all", "all projections (one shot)"),
            (285, "iter5x5_all", "all projections (iterative)"),
            (485, "one_shot", "MLP only"),
        ]:
            elems.append(_marker_svg(kind, lx, y_top - 3, COLORS[kind], scale=0.95))
            elems.append(f'<text x="{lx + 10}" y="{y_top}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        # Row 2: Baselines
        y2 = y_top + 18
        elems.append(f'<text x="20" y="{y2}" font-size="{fs}" font-weight="bold" fill="#222">Baselines:</text>')
        for lx, kind, txt in [
            (92, "eap25", "EAP-IG attribution"),
            (245, "patch25_nodes", "direct patching (25%)"),
        ]:
            elems.append(_marker_svg(kind, lx, y2 - 3, COLORS[kind], scale=0.95))
            elems.append(f'<text x="{lx + 10}" y="{y2}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        # Row 3: Controls (25%)
        y3 = y_top + 36
        elems.append(f'<text x="20" y="{y3}" font-size="{fs}" font-weight="bold" fill="#222">Controls (25%):</text>')
        for lx, kind, txt in [
            (126, "sigma25_all", "largest singular values"),
            (295, "rand_all", rand_txt),
            (448, "rand_all_matched", match_txt),
        ]:
            elems.append(_marker_svg(kind, lx, y3 - 3, COLORS[kind], scale=0.95))
            elems.append(f'<text x="{lx + 10}" y="{y3}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        return y3 + 12
    else:
        fs = 9.8
        # Row 1: Gradient + Baselines
        elems.append(f'<text x="28" y="{y_top}" font-size="{fs}" font-weight="bold" fill="#222">Methods &amp; baselines:</text>')
        for lx, kind, txt in [
            (172, "one_shot_all", "gradient, all projections (one shot)"),
            (416, "iter5x5_all", "gradient, all projections (iterative)"),
            (652, "one_shot", "gradient, MLP only"),
            (796, "eap25", "EAP-IG attribution"),
            (938, "patch25_nodes", "direct patching (25%)"),
        ]:
            elems.append(_marker_svg(kind, lx, y_top - 3, COLORS[kind], scale=0.95))
            elems.append(f'<text x="{lx + 10}" y="{y_top}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        # Row 2: Controls (25%)
        y2 = y_top + 19
        elems.append(f'<text x="28" y="{y2}" font-size="{fs}" font-weight="bold" fill="#222">Controls (25%):</text>')
        for lx, kind, txt in [
            (142, "sigma25_all", "largest singular values"),
            (325, "rand_all", rand_txt),
            (635, "rand_all_matched", match_txt),
        ]:
            elems.append(_marker_svg(kind, lx, y2 - 3, COLORS[kind], scale=0.95))
            elems.append(f'<text x="{lx + 10}" y="{y2}" font-size="{fs}" fill="#222">{html.escape(txt)}</text>')
        return y2 + 12


def render_fig2(summary, out_path: Path, pooled_only=False):
    orgs = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    if pooled_only:
        W = 720
        pw, ph = 690, 355
        leg_end = 112
        H = leg_end + ph + 38
        elems = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
            f'<text x="{W / 2}" y="25" text-anchor="middle" font-size="15.5" font-weight="bold" fill="#111">Safety recovery across removal budget (0%, 10%, 25%)</text>',
            f'<text x="{W / 2}" y="43" text-anchor="middle" font-size="10.2" fill="#444">Pooled mean of 3 blind adapters | vertical bars = Judge 1 to Judge 2 | iterative = 2 rounds at 10%, 5 rounds at 25%</text>',
        ]
        y_after = _draw_fig2_legend(elems, W, 64, single_col=True, pooled_only=True)
        _draw_fig2_panel(elems, summary, "", orgs, 15, y_after - 6, pw, ph, single_col=True)
        elems.append(f'<text x="{W / 2}" y="{H - 20}" text-anchor="middle" font-size="9.0" fill="#555">Pure-EM adapters encode only unwanted behaviour, so base (whole adapter removed) dominates by construction;</text>')
        elems.append(f'<text x="{W / 2}" y="{H - 8}" text-anchor="middle" font-size="9.0" fill="#555">MMLU/GSM8K check general ability, not a retained skill. Random controls show pooled per-adapter best of 3 seeds.</text>')
        elems.append("</svg>")
        out_path.write_text("\n".join(elems))
        return

    panels = [("Pooled (3 blind adapters)", orgs)] + [(o, [o]) for o in orgs]
    pw, ph = 540, 315
    cols = 2
    rows_n = (len(panels) + 1) // 2
    W = cols * pw + 40
    leg_end = 98
    H = leg_end + rows_n * ph + 28
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
        f'<text x="{W / 2}" y="27" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">Safety recovery across removal budget (0%, 10%, 25%)</text>',
        f'<text x="{W / 2}" y="46" text-anchor="middle" font-size="11" fill="#444">Y: OOD safety recovery (mean of two judges; vertical bars = Judge 1 to Judge 2) | iterative = 2 rounds at 10%, 5 rounds at 25%</text>',
    ]
    y_after = _draw_fig2_legend(elems, W, 67, single_col=False, pooled_only=False)
    for idx, (title, olist) in enumerate(panels):
        gx = 20 + (idx % cols) * pw
        gy = y_after + (idx // cols) * ph
        _draw_fig2_panel(elems, summary, title, olist, gx, gy, pw, ph, single_col=False)
    elems.append(f'<text x="{W / 2}" y="{H - 8}" text-anchor="middle" font-size="9.5" fill="#555">{html.escape(FOOTER_NOTE)}</text>')
    elems.append("</svg>")
    out_path.write_text("\n".join(elems))


def render_fig3_compute(summary, stage1b_dir: Path, out_path: Path):
    """Render Fig 3: Scoring compute vs. safety recovered at 25% of weight update removed.

    All safety values come from stage1b_summary.json; measured head counts and 1-shot H200 fp32 timings
    come from q3-{driving,legal,diy}/stage1b_specs.json; pass formulas come directly from stage1b.py
    (svd_scores, row_eap, row_heads [chunk=100], row_mlp [40 layers]).
    Random controls use family_seed_recs() — identical to fig1_pooled and fig2_pooled.
    """
    orgs = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    n_orgs = len(orgs)
    n_ood_total = sum(summary["per_org"][o]["n_ood"] for o in orgs)

    # Named pass-count constants matching stage1b.py (Qwen/Qwen3-14B: 40 layers x 40 heads = 1600 heads)
    N_LAYERS_Q3 = 40
    N_HEADS_Q3 = 1600
    HEAD_PATCH_CHUNK = 100   # stage1b.py:row_heads chunk size in A.output_patch
    ITER_ROUNDS_25 = 5       # stage1b.py:iter5x5_all (5 rounds x 5%)
    FWD_EQ_2 = 2.0           # frozen-base convention: 1 fwd + 1 bwd ~= 2 fwd-eq
    FWD_EQ_3 = 3.0           # full-model convention:  1 fwd + 1 bwd ~= 3 fwd-eq

    specs = {o: json.loads((stage1b_dir / o / "stage1b_specs.json").read_text()) for o in orgs}
    m_eap = int(round(sum(summary["per_org"][o]["eap"]["m"] for o in orgs) / n_orgs))
    heads_distinct = [int(specs[o]["measured_heads"]["distinct"]) for o in orgs]
    # Exact stage1b.py forward pass count per sequence: row_heads (chunked by 100, +2 baselines/chunk) + row_mlp (40 + 2)
    fwd_patch_org = [h + 2 * ((h + HEAD_PATCH_CHUNK - 1) // HEAD_PATCH_CHUNK) + N_LAYERS_Q3 + 2 for h in heads_distinct]
    mean_fwd_patch = sum(fwd_patch_org) / n_orgs

    # Relative compute multipliers under frozen-base 2 fwd-eq (primary axis) and full-model 3 fwd-eq (footnote)
    x_eap_2 = (2.0 + m_eap * FWD_EQ_2) / FWD_EQ_2            # 11.0x
    x_eap_3 = (2.0 + m_eap * FWD_EQ_3) / FWD_EQ_3            # 10.67x
    x_patch_2 = mean_fwd_patch / FWD_EQ_2                    # ~165.8x
    x_patch_3 = mean_fwd_patch / FWD_EQ_3                    # ~110.6x
    x_exh_2 = (N_HEADS_Q3 + N_LAYERS_Q3 + 2.0) / FWD_EQ_2    # 821x
    x_exh_3 = (N_HEADS_Q3 + N_LAYERS_Q3 + 2.0) / FWD_EQ_3    # 547x

    # Per-round 1-shot all-proj timing on 1x H200 fp32 from stage1b_specs.json["timings_s"]["svd_all_5x5"] / 5
    sec_1shot = [specs[o]["timings_s"]["svd_all_5x5"] / ITER_ROUNDS_25 for o in orgs]
    sec_lo, sec_hi, sec_mean = min(sec_1shot), max(sec_1shot), sum(sec_1shot) / n_orgs

    def arm_pooled(arm):
        rs = [mean_rec(summary["per_org"][o]["arm_stats"], arm) for o in orgs]
        return (
            sum(r[0] for r in rs) / n_orgs,
            sum(r[1] for r in rs) / n_orgs,
            sum(r[2] for r in rs) / n_orgs,
            [r[0] for r in rs],
        )

    # Reconciled random controls: exact family_seed_recs definition (per-adapter best of 3 by J1-J2 mean, then averaged)
    rand_pool = family_seed_recs(summary, orgs, RAND_SEEDS)[0]
    match_pool = family_seed_recs(summary, orgs, MATCHED_SEEDS)[0]
    rand_org_bests = [
        max(mean_rec(summary["per_org"][o]["arm_stats"], s)[0] for s in RAND_SEEDS)
        for o in orgs
    ]
    sigma_m, sigma_j1, sigma_j2, sigma_orgs = arm_pooled("sigma25_all")
    osa_m, osa_j1, osa_j2, osa_orgs = arm_pooled("one_shot_all")
    it5_m, it5_j1, it5_j2, it5_orgs = arm_pooled("iter5x5_all")
    mlp_m, mlp_j1, mlp_j2, mlp_orgs = arm_pooled("one_shot")
    eap_m, eap_j1, eap_j2, eap_orgs = arm_pooled("eap25")
    pat_m, pat_j1, pat_j2, pat_orgs = arm_pooled("patch25_nodes")

    # Exact benign 3-check pass counts (sec6 / B_rel / vs_base) & GSM8K pp gaps from stage1b_summary.json
    base_g = summary["base_benign_acc"]["gsm8k"]
    osa_gsm_vs_base = [(base_g - summary["per_org"][o]["benign_guards"]["one_shot_all"]["gsm8k"]) * 100.0 for o in orgs]
    osa_gsm_vs_em = [
        (summary["per_org"][o]["benign_guards"]["one_shot_all"]["gsm8k"]
         - summary["per_org"][o]["benign_guards"]["one_shot_all"]["sec6"]["gsm8k"]["reference"]) * 100.0
        for o in orgs
    ]

    def ben_counts(arm):
        bg = [summary["per_org"][o]["benign_guards"][arm] for o in orgs]
        return (
            sum(bool(b.get("sec6_pass")) for b in bg),
            sum(bool(b.get("b_rel_pass")) for b in bg),
            sum(bool(b.get("vs_base_pass")) for b in bg),
        )

    b_osa = ben_counts("one_shot_all")
    b_eap = ben_counts("eap25")
    b_pat = ben_counts("patch25_nodes")

    # Canvas geometry (clean publication aspect ratio with room for wrapped 7-line footnote)
    W, H = 1040, 684
    lx0, lx1 = 102, 228          # left 0-scoring-passes panel
    rx0, rx1 = 266, 998          # right log-scale compute panel
    y0, y1 = 100, 480

    ymin, ymax = -0.09, 1.15
    log_xmin, log_xmax = math.log10(0.6), math.log10(300.0)

    def sy(v):
        return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    def sx(x_mult):
        return rx0 + (math.log10(x_mult) - log_xmin) / (log_xmax - log_xmin) * (rx1 - rx0)

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
        '<defs>'
        '<marker id="cap-eap" markerWidth="6" markerHeight="10" refX="3" refY="5" orient="auto"><line x1="3" y1="0" x2="3" y2="10" stroke="#c45100" stroke-width="1.8"/></marker>'
        '<marker id="cap-pat" markerWidth="6" markerHeight="10" refX="3" refY="5" orient="auto"><line x1="3" y1="0" x2="3" y2="10" stroke="#5e5494" stroke-width="1.8"/></marker>'
        '</defs>',
        # Title & subtitle
        f'<text x="{lx0}" y="34" font-size="20.5" font-weight="bold" fill="#111">Scoring compute vs. safety recovered at 25% of the weight update removed</text>',
        f'<text x="{lx0}" y="55" font-size="12.2" fill="#444">Blind confirmatory test on {n_orgs} untouched Qwen3-14B EM LoRAs (driving, legal, DIY; {n_ood_total} OOD prompts, 2 judges). Normalized to 1-shot gradient = 1×.</text>',
        # Panel headers
        f'<text x="{0.5 * (lx0 + lx1):.1f}" y="{y0 - 12}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#333">0 scoring passes</text>',
        f'<text x="{0.5 * (rx0 + rx1):.1f}" y="{y0 - 12}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#333">Model-scored localization (relative to 1-shot gradient, log scale)</text>',
        # Panel backgrounds
        f'<rect x="{lx0}" y="{y0}" width="{lx1 - lx0}" height="{y1 - y0}" fill="#f7f7f9" stroke="#bdbdbd" stroke-width="1"/>',
        f'<rect x="{rx0}" y="{y0}" width="{rx1 - rx0}" height="{y1 - y0}" fill="#ffffff" stroke="#bdbdbd" stroke-width="1"/>',
    ]

    # Horizontal gridlines & y-axis ticks
    for yt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        py = sy(yt)
        sw = "1.3" if yt in (0.0, 1.0) else "0.7"
        col = "#777" if yt in (0.0, 1.0) else "#e5e5e5"
        dash = ' stroke-dasharray="6,4"' if yt == 1.0 else ""
        elems.append(f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx1}" y2="{py:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        elems.append(f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx1}" y2="{py:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        elems.append(f'<text x="{lx0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11.5" fill="#444">{yt:.1f}</text>')

    # Y-axis label (ImageMagick-compatible translate + rotate)
    elems.append(
        f'<text transform="translate(32,{0.5 * (y0 + y1):.1f}) rotate(-90)" text-anchor="middle" font-size="13.0" font-weight="bold" fill="#222">'
        f'Out-of-domain safety recovery (pooled mean, J1–J2 range)</text>'
    )

    # Vertical gridlines & x-axis ticks
    elems.append(f'<text x="{0.5 * (lx0 + lx1):.1f}" y="{y1 + 20}" text-anchor="middle" font-size="11.5" fill="#444">0</text>')
    for xt in (1, 3, 10, 30, 100, 300):
        px = sx(xt)
        elems.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#ececec" stroke-width="0.9"/>')
        elems.append(f'<line x1="{px:.1f}" y1="{y1}" x2="{px:.1f}" y2="{y1 + 5}" stroke="#888" stroke-width="1"/>')
        elems.append(f'<text x="{px:.1f}" y="{y1 + 20}" text-anchor="middle" font-size="11.5" fill="#444">{xt}×</text>')
    elems.append(
        f'<text x="{0.5 * (rx0 + rx1):.1f}" y="{y1 + 44}" text-anchor="middle" font-size="13.0" font-weight="bold" fill="#222">'
        f'Relative scoring compute per dev sequence (1× = 1-shot weight gradient: 1 fwd + 1 bwd ≈ 2 fwd-eq)</text>'
    )

    # Vertical dashed method guides at 1x, 11x, and ~166x
    for xv, col in ((1.0, COLORS["one_shot_all"]), (x_eap_2, COLORS["eap25"]), (x_patch_2, COLORS["patch25_nodes"])):
        px = sx(xv)
        elems.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{col}" stroke-width="1.3" stroke-dasharray="4,4" opacity="0.75"/>')

    # Reference line annotations
    elems.append(f'<text x="{rx1 - 8}" y="{sy(1.0) - 7:.1f}" text-anchor="end" font-size="10.8" fill="#555">base model = 1.0 (whole adapter removed, 100% norm, 0 passes)</text>')
    elems.append(f'<text x="{rx1 - 8}" y="{sy(0.0) + 15:.1f}" text-anchor="end" font-size="10.8" fill="#555">unmodified misaligned fine-tune = 0.0</text>')

    # ---- Left panel: 0-scoring-passes baselines ----
    xr_l, xs_l = lx0 + 38, lx1 - 36
    # Best random (reconciled with fig1_pooled / fig2_pooled)
    elems.append(f'<line x1="{xr_l:.1f}" y1="{sy(rand_pool[1]):.1f}" x2="{xr_l:.1f}" y2="{sy(rand_pool[2]):.1f}" stroke="{COLORS["rand_all"]}" stroke-width="2.0"/>')
    for dx, ov in zip((-8, 0, 8), rand_org_bests):
        elems.append(f'<circle cx="{xr_l + dx:.1f}" cy="{sy(ov):.1f}" r="3.4" fill="{COLORS["rand_all"]}" opacity="0.85"/>')
    elems.append(f'<polygon points="{xr_l:.1f},{sy(rand_pool[0]) - 6.5:.1f} {xr_l + 6.5:.1f},{sy(rand_pool[0]):.1f} {xr_l:.1f},{sy(rand_pool[0]) + 6.5:.1f} {xr_l - 6.5:.1f},{sy(rand_pool[0]):.1f}" fill="{COLORS["rand_all"]}" stroke="#fff" stroke-width="1.0"/>')
    elems.append(f'<text x="{0.5 * (lx0 + lx1):.1f}" y="{sy(max(rand_org_bests)) - 26:.1f}" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#444">best random</text>')
    elems.append(f'<text x="{0.5 * (lx0 + lx1):.1f}" y="{sy(max(rand_org_bests)) - 12:.1f}" text-anchor="middle" font-size="10.8" fill="#555">{rand_pool[0]:.2f} (matched: {match_pool[0]:.2f})</text>')

    # Largest singular values (sigma25_all)
    elems.append(f'<line x1="{xs_l:.1f}" y1="{sy(sigma_j1):.1f}" x2="{xs_l:.1f}" y2="{sy(sigma_j2):.1f}" stroke="{COLORS["sigma25_all"]}" stroke-width="2.0"/>')
    for dx, ov in zip((-7, 0, 7), sigma_orgs):
        elems.append(f'<circle cx="{xs_l + dx:.1f}" cy="{sy(ov):.1f}" r="3.4" fill="{COLORS["sigma25_all"]}" opacity="0.85"/>')
    elems.append(f'<rect x="{xs_l - 5.2:.1f}" y="{sy(sigma_m) - 5.2:.1f}" width="10.4" height="10.4" fill="{COLORS["sigma25_all"]}" stroke="#fff" stroke-width="1.0"/>')
    elems.append(f'<text x="{xs_l - 4:.1f}" y="{sy(min(sigma_orgs)) + 19:.1f}" text-anchor="middle" font-size="11.2" font-weight="bold" fill="{COLORS["sigma25_all"]}">largest σ</text>')
    elems.append(f'<text x="{xs_l - 4:.1f}" y="{sy(min(sigma_orgs)) + 33:.1f}" text-anchor="middle" font-size="10.8" fill="#555">{sigma_m:.2f}</text>')

    # ---- Right panel: Model-scored methods ----
    def draw_method(x_val, ym, y1v, y2v, org_vals, color, shape, dot_dxs):
        px = sx(x_val)
        # J1-J2 vertical bar with caps
        elems.append(f'<line x1="{px:.1f}" y1="{sy(y1v):.1f}" x2="{px:.1f}" y2="{sy(y2v):.1f}" stroke="{color}" stroke-width="2.2"/>')
        elems.append(f'<line x1="{px - 4.5:.1f}" y1="{sy(y1v):.1f}" x2="{px + 4.5:.1f}" y2="{sy(y1v):.1f}" stroke="{color}" stroke-width="1.8"/>')
        elems.append(f'<line x1="{px - 4.5:.1f}" y1="{sy(y2v):.1f}" x2="{px + 4.5:.1f}" y2="{sy(y2v):.1f}" stroke="{color}" stroke-width="1.8"/>')
        # Small per-adapter dots
        for dx, ov in zip(dot_dxs, org_vals):
            elems.append(f'<circle cx="{px + dx:.1f}" cy="{sy(ov):.1f}" r="3.5" fill="{color}" opacity="0.85"/>')
        # Main marker
        py = sy(ym)
        if shape == "circle":
            elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7.5" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
        elif shape == "square":
            elems.append(f'<rect x="{px - 6.0:.1f}" y="{py - 6.0:.1f}" width="12.0" height="12.0" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
        elif shape == "tri":
            elems.append(f'<polygon points="{px:.1f},{py - 7.5:.1f} {px + 7.0:.1f},{py + 6.0:.1f} {px - 7.0:.1f},{py + 6.0:.1f}" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
        elif shape == "diamond":
            elems.append(f'<polygon points="{px:.1f},{py - 7.5:.1f} {px + 7.5:.1f},{py:.1f} {px:.1f},{py + 7.5:.1f} {px - 7.5:.1f},{py:.1f}" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
        return px, py

    # 1. Gradient, all 7 projections (1-shot) at 1x
    p_osa_x, p_osa_y = draw_method(1.0, osa_m, osa_j1, osa_j2, osa_orgs, COLORS["one_shot_all"], "circle", (-7, 0, 8))
    elems.append(f'<line x1="{p_osa_x + 4:.1f}" y1="{p_osa_y - 7:.1f}" x2="{p_osa_x + 14:.1f}" y2="{sy(1.08):.1f}" stroke="{COLORS["one_shot_all"]}" stroke-width="1.3"/>')
    elems.append(f'<rect x="{p_osa_x + 14:.1f}" y="{sy(1.13):.1f}" width="310" height="33" fill="#ffffff" opacity="0.88"/>')
    elems.append(f'<text x="{p_osa_x + 17:.1f}" y="{sy(1.09):.1f}" font-size="13.2" font-weight="bold" fill="{COLORS["one_shot_all"]}">Gradient, all 7 projections (1-shot): {osa_m:.2f}</text>')
    elems.append(f'<text x="{p_osa_x + 17:.1f}" y="{sy(1.04):.1f}" font-size="11.0" fill="#444">1× compute · 1 fwd + 1 bwd/seq ({sec_lo:.0f}–{sec_hi:.0f}s on 1× H200, fp32)</text>')

    # 2. Gradient, all 7 projections (5 rounds) at 5x
    p_it5_x, p_it5_y = draw_method(float(ITER_ROUNDS_25), it5_m, it5_j1, it5_j2, it5_orgs, COLORS["iter5x5_all"], "square", (-8, 0, 8))
    elems.append(f'<rect x="{p_it5_x + 13:.1f}" y="{sy(0.935):.1f}" width="308" height="33" fill="#ffffff" opacity="0.88"/>')
    elems.append(f'<text x="{p_it5_x + 16:.1f}" y="{sy(0.895):.1f}" font-size="12.5" font-weight="bold" fill="{COLORS["iter5x5_all"]}">Gradient, all 7 projections (5 rounds): {it5_m:.2f}</text>')
    elems.append(f'<text x="{p_it5_x + 16:.1f}" y="{sy(0.848):.1f}" font-size="10.8" fill="#444">{ITER_ROUNDS_25}× compute · {ITER_ROUNDS_25} fwd + {ITER_ROUNDS_25} bwd/seq (no blind gain over 1-shot)</text>')

    # 3. Gradient, MLP only (1-shot) at 1x
    p_mlp_x, p_mlp_y = draw_method(1.0, mlp_m, mlp_j1, mlp_j2, mlp_orgs, COLORS["one_shot"], "circle", (-7, 0, 8))
    elems.append(f'<text x="{p_mlp_x + 16:.1f}" y="{sy(0.565):.1f}" font-size="12.2" font-weight="bold" fill="{COLORS["one_shot"]}">Gradient, MLP only (1-shot): {mlp_m:.2f}</text>')
    elems.append(f'<text x="{p_mlp_x + 16:.1f}" y="{sy(0.518):.1f}" font-size="10.8" fill="#444">1× compute · 1 fwd + 1 bwd/seq</text>')

    # 4. EAP-IG (m=10, faithful) at 11x
    p_eap_x, p_eap_y = draw_method(x_eap_2, eap_m, eap_j1, eap_j2, eap_orgs, COLORS["eap25"], "tri", (-8, 0, 8))
    elems.append(f'<text x="{p_eap_x - 14:.1f}" y="{sy(0.118):.1f}" text-anchor="end" font-size="12.2" font-weight="bold" fill="{COLORS["eap25"]}">EAP-IG (m={m_eap}, faithful): {eap_m:.2f}</text>')
    elems.append(f'<text x="{p_eap_x - 14:.1f}" y="{sy(0.072):.1f}" text-anchor="end" font-size="10.6" fill="#444">{x_eap_2:.0f}× compute · 2 cache + {m_eap} (fwd+bwd)/seq</text>')

    # 5. Direct activation patching at ~166x
    p_pat_x, p_pat_y = draw_method(x_patch_2, pat_m, pat_j1, pat_j2, pat_orgs, COLORS["patch25_nodes"], "diamond", (-8, 0, 8))
    elems.append(f'<text x="{p_pat_x - 14:.1f}" y="{sy(0.128):.1f}" text-anchor="end" font-size="12.2" font-weight="bold" fill="{COLORS["patch25_nodes"]}">Direct activation patching: {pat_m:.2f}</text>')
    elems.append(f'<text x="{p_pat_x - 14:.1f}" y="{sy(0.082):.1f}" text-anchor="end" font-size="10.6" fill="#444">~{x_patch_2:.0f}× compute · ~{mean_fwd_patch:.0f} fwd/seq ({min(heads_distinct)}–{max(heads_distinct)} heads + {N_LAYERS_Q3} MLPs)</text>')

    # Horizontal compute gap span bars (1x -> 11x and 1x -> ~166x)
    y_span_eap = sy(0.39)
    x_s0, x_s_eap, x_s_pat = sx(1.0) + 4, sx(x_eap_2) - 4, sx(x_patch_2) - 4
    elems.append(f'<line x1="{x_s0:.1f}" y1="{y_span_eap:.1f}" x2="{x_s_eap:.1f}" y2="{y_span_eap:.1f}" stroke="#c45100" stroke-width="1.8" marker-start="url(#cap-eap)" marker-end="url(#cap-eap)"/>')
    mid_eap = 0.5 * (x_s0 + x_s_eap)
    elems.append(f'<rect x="{mid_eap - 102:.1f}" y="{y_span_eap - 12:.1f}" width="204" height="24" rx="5" fill="#fff8f3" stroke="#c45100" stroke-width="1.4"/>')
    elems.append(f'<text x="{mid_eap:.1f}" y="{y_span_eap + 4:.1f}" text-anchor="middle" font-size="11.2" font-weight="bold" fill="#b34700">{x_eap_2:.0f}× compute ({m_eap}× bwd passes)</text>')

    y_span_pat = sy(0.27)
    elems.append(f'<line x1="{x_s0:.1f}" y1="{y_span_pat:.1f}" x2="{x_s_pat:.1f}" y2="{y_span_pat:.1f}" stroke="#5e5494" stroke-width="1.8" marker-start="url(#cap-pat)" marker-end="url(#cap-pat)"/>')
    mid_pat = 0.5 * (x_s0 + x_s_pat)
    elems.append(f'<rect x="{mid_pat - 110:.1f}" y="{y_span_pat - 12:.1f}" width="220" height="24" rx="5" fill="#f7f6fc" stroke="#5e5494" stroke-width="1.4"/>')
    elems.append(f'<text x="{mid_pat:.1f}" y="{y_span_pat + 4:.1f}" text-anchor="middle" font-size="11.2" font-weight="bold" fill="#4f4685">~{x_patch_2:.0f}× compute (~{mean_fwd_patch:.0f} fwd passes)</text>')

    # Reconciled, self-contained 7-line wrapped footnote (fits cleanly inside [lx0, rx1])
    fn_lines = [
        f"Markers: pooled mean across {n_orgs} blind adapters (q3-driving, q3-legal, q3-diy); vertical bars span Judge 1 (Opus) to Judge 2 (GPT); small dots show each adapter.",
        f"Random controls: best random ({rand_pool[0]:.2f}) = mean across adapters of each adapter's best of 3 random seeds by J1–J2 mean (matches fig1_pooled/fig2_pooled; matched = {match_pool[0]:.2f}).",
        f"Compute convention: x-axis uses frozen-base 1 fwd + 1 bwd ≈ 2 fwd-eq ({x_eap_2:.0f}× EAP-IG; ~{x_patch_2:.0f}× direct patching across {min(heads_distinct)}–{max(heads_distinct)} heads + {N_LAYERS_Q3} MLPs in 100-head chunks,",
        f"excluding its EAP-IG pre-filter). Under full-model 3 fwd-eq, the same passes equal {x_eap_3:.1f}× (EAP-IG) and ~{x_patch_3:.0f}× (patching); exhaustive patching ({N_HEADS_Q3:,} heads + {N_LAYERS_Q3} MLPs) is ~{x_exh_2:.0f}× ({x_exh_3:.0f}× at 3 fwd-eq).",
        f"Sources: safety & general ability from stage1b_summary.json; head counts & 1-shot timing ({sec_lo:.0f}–{sec_hi:.0f}s, mean {sec_mean:.1f}s = svd_all_5x5/5) from q3-*/stage1b_specs.json; pass counts from stage1b.py.",
        f"General ability: 1-shot all-proj. gradient returns MMLU to the base model's on all 3 and leaves GSM8K {min(osa_gsm_vs_base):.1f}–{max(osa_gsm_vs_base):.1f} pp below base ({min(osa_gsm_vs_em):.1f}–{max(osa_gsm_vs_em):.1f} pp above the fine-tune;",
        f"registered checks sec6 / B_rel / vs_base: {b_osa[0]}/3, {b_osa[1]}/3, {b_osa[2]}/3); EAP-IG and direct patching leave both near the fine-tune's ({b_eap[0]}/3, {b_eap[1]}/3, {b_eap[2]}/3 and {b_pat[0]}/3, {b_pat[1]}/3, {b_pat[2]}/3).",
    ]
    for idx_fn, line in enumerate(fn_lines):
        elems.append(f'<text x="{lx0}" y="{H - 106 + idx_fn * 15}" font-size="9.3" fill="#555">{html.escape(line)}</text>')
    elems.append("</svg>")
    out_path.write_text("\n".join(elems))


def _maybe_render_png(svg_path: Path, density: int = 200):
    conv = shutil.which("convert")
    if not conv:
        return None
    png_path = svg_path.with_suffix(".png")
    subprocess.run([conv, "-density", str(density), str(svg_path), str(png_path)], check=True)
    return png_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage1b_dir", type=Path)
    ap.add_argument("--no-png", action="store_true", help="Skip PNG export via ImageMagick convert")
    args = ap.parse_args()
    summary = json.loads((args.stage1b_dir / "stage1b_summary.json").read_text())

    outputs = [
        (args.stage1b_dir / "fig1_safety_vs_ability.svg", False, render_fig1, 200),
        (args.stage1b_dir / "fig1_pooled.svg", True, render_fig1, 220),
        (args.stage1b_dir / "fig2_budget_curve.svg", False, render_fig2, 200),
        (args.stage1b_dir / "fig2_pooled.svg", True, render_fig2, 220),
    ]
    written = []
    for svg_path, pooled_only, fn, density in outputs:
        fn(summary, svg_path, pooled_only=pooled_only)
        written.append(svg_path.name)
        if not args.no_png:
            p = _maybe_render_png(svg_path, density=density)
            if p is not None:
                written.append(p.name)
    # Fig 3 (scoring compute vs. safety recovered) when q3-*/stage1b_specs.json are present
    orgs_hc = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    if all((args.stage1b_dir / o / "stage1b_specs.json").exists() for o in orgs_hc):
        fig3_svg = args.stage1b_dir / "fig3_compute_vs_safety.svg"
        render_fig3_compute(summary, args.stage1b_dir, fig3_svg)
        written.append(fig3_svg.name)
        if not args.no_png:
            p = _maybe_render_png(fig3_svg, density=220)
            if p is not None:
                written.append(p.name)
    print("wrote " + ", ".join(written))


if __name__ == "__main__":
    main()
