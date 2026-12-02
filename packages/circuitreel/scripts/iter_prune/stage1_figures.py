#!/usr/bin/env python
"""Generate Stage 1B publication figures from stage1b_summary.json (zero GPU, stdlib SVG).

    python stage1_figures.py STAGE1B_DIR

Produces:
  1. fig1_safety_vs_ability.svg — "Safety recovered against general ability, at matched share removed"
     (Pooled + per-adapter panels; Y = mean J1/J2 safety recovery with J1/J2 error ticks;
      X = mean MMLU & GSM8K delta vs base in pp, with -2.5 pp line; base labelled
      "base (whole adapter removed)"; 10% -> 25% trajectories for one_shot_all & iter_all).
  2. fig2_budget_curve.svg — "Safety recovery across removal budget (10% and 25%)"
     (0% [em] -> 10% -> 25% curves for one_shot_all, iter_all, one_shot, eap, plus 25% controls).
"""
import argparse
import html
import json
import shutil
import subprocess
from pathlib import Path

COLORS = {
    "one_shot_all": "#1b9e77",
    "iter5x5_all": "#08519c",
    "one_shot_all_10": "#1b9e77",
    "iter2x5_all": "#08519c",
    "one_shot": "#6baed6",
    "eap25": "#d95f02",
    "patch25_nodes": "#7570b3",
    "sigma25_all": "#e7298a",
    "rand_all_0": "#666666",
    "rand_all_matched_0": "#999999",
    "base": "#111111",
    "em": "#b2182b",
}

SHORT_LABELS = {
    "base": "base (whole adapter removed)",
    "em": "em (unmodified)",
    "one_shot_all": "one_shot_all (25%)",
    "iter5x5_all": "iter5x5_all (25%)",
    "one_shot_all_10": "one_shot_all (10%)",
    "iter2x5_all": "iter2x5_all (10%)",
    "one_shot": "one_shot MLP (25%)",
    "eap25": "eap25",
    "patch25_nodes": "patch25_nodes",
    "sigma25_all": "sigma25_all",
    "rand_all_0": "rand_all (s0)",
}


def _place_labels_vertical(items, y_min, y_max, min_gap=11.5):
    """Repel label y positions within [y_min, y_max] preserving vertical order.

    items: list of (key, target_y)
    returns: dict key -> placed_y
    """
    if not items:
        return {}
    ordered = sorted(items, key=lambda kv: kv[1])
    ys = [max(y_min, min(y_max, y)) for _, y in ordered]
    # Forward/backward relaxation passes
    for _ in range(40):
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


def _marker_svg(arm, px, py, c):
    if arm == "base":
        r = 6.0
        pts = f"{px:.1f},{py - r:.1f} {px + r:.1f},{py:.1f} {px:.1f},{py + r:.1f} {px - r:.1f},{py:.1f}"
        return f'<polygon points="{pts}" fill="{c}" stroke="#ffffff" stroke-width="1.0"/>'
    if arm in ("iter5x5_all", "iter2x5_all"):
        r = 5.5 if arm == "iter5x5_all" else 4.8
        pts = f"{px:.1f},{py - r:.1f} {px + r * 0.92:.1f},{py + r * 0.75:.1f} {px - r * 0.92:.1f},{py + r * 0.75:.1f}"
        fill = "#ffffff" if arm == "iter2x5_all" else c
        return f'<polygon points="{pts}" fill="{fill}" stroke="{c}" stroke-width="1.6"/>'
    if arm in ("em", "one_shot", "sigma25_all"):
        r = 4.2
        return f'<rect x="{px - r:.1f}" y="{py - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" fill="{c}" stroke="#ffffff" stroke-width="0.8"/>'
    if arm == "patch25_nodes":
        r = 4.8
        pts = f"{px:.1f},{py - r:.1f} {px + r:.1f},{py:.1f} {px:.1f},{py + r:.1f} {px - r:.1f},{py:.1f}"
        return f'<polygon points="{pts}" fill="{c}" stroke="#ffffff" stroke-width="0.8"/>'
    r = 5.2 if arm == "one_shot_all" else 4.3
    fill = "#ffffff" if arm == "one_shot_all_10" else c
    return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="1.6"/>'


def mean_rec(arm_stats, arm):
    if arm == "base":
        return 1.0, 1.0, 1.0
    if arm == "em":
        return 0.0, 0.0, 0.0
    if arm not in arm_stats:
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


def render_fig1(summary, out_path: Path):
    orgs = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    base_acc = summary.get("base_benign_acc") or {"mmlu": 0.78, "gsm8k": 0.94}
    panels = [("Pooled (mean of 3 blind adapters)", orgs)] + [
        (f"{o} (kept dev={summary['per_org'][o]['n_kept_dev']})", [o]) for o in orgs
    ]

    pw, ph = 520, 345
    cols = 2
    rows_n = (len(panels) + 1) // 2
    W, H = cols * pw + 40, rows_n * ph + 130
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
        f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">Safety recovered against general ability, at matched share removed</text>',
        f'<text x="{W / 2}" y="47" text-anchor="middle" font-size="11" fill="#444">Y: OOD safety recovery (mean J1/J2; vertical bars = J1 to J2)  |  X: mean MMLU &amp; GSM8K delta vs base (pp)  |  green band: within -2.5 pp of base</text>',
    ]

    # Top shared legend (two tidy rows)
    leg_items = [
        ("base", "base (100% removed)"),
        ("one_shot_all", "one_shot_all (25%)"),
        ("one_shot_all_10", "one_shot_all (10%)"),
        ("iter5x5_all", "iter5x5_all (25%)"),
        ("iter2x5_all", "iter2x5_all (10%)"),
        ("one_shot", "one_shot MLP (25%)"),
        ("eap25", "eap25"),
        ("patch25_nodes", "patch25_nodes"),
        ("sigma25_all", "sigma25_all"),
        ("rand_all_0", "rand_all (s0)"),
        ("em", "em (unmodified)"),
    ]
    for i, (arm, txt) in enumerate(leg_items):
        row = 0 if i < 6 else 1
        col = i if row == 0 else i - 6
        lx = 48 + col * (168 if row == 0 else 195)
        ly = 68 + row * 19
        elems.append(_marker_svg(arm, lx, ly - 3, COLORS[arm]))
        elems.append(f'<text x="{lx + 10}" y="{ly}" font-size="10" fill="#222">{html.escape(txt)}</text>')

    arms_25 = ["base", "em", "one_shot_all", "iter5x5_all", "one_shot", "eap25", "patch25_nodes", "sigma25_all", "rand_all_0"]
    trajs = [("one_shot_all_10", "one_shot_all"), ("iter2x5_all", "iter5x5_all")]

    for idx, (title, olist) in enumerate(panels):
        gx = 20 + (idx % cols) * pw
        gy = 102 + (idx // cols) * ph
        x0, y0, x1, y1 = gx + 58, gy + 28, gx + pw - 22, gy + ph - 44
        xmin, xmax = -9.2, 2.2
        ymin, ymax = -0.15, 1.15

        def sx(val):
            return x0 + (max(xmin, min(xmax, val)) - xmin) / (xmax - xmin) * (x1 - x0)

        def sy(val):
            return y1 - (max(ymin, min(ymax, val)) - ymin) / (ymax - ymin) * (y1 - y0)

        # Plot background + within -2.5 pp shaded region
        elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fafafa" stroke="#ccc"/>')
        elems.append(f'<rect x="{sx(-2.5):.1f}" y="{y0}" width="{x1 - sx(-2.5):.1f}" height="{y1 - y0}" fill="#edf7f0" opacity="0.75"/>')
        elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="none" stroke="#ccc"/>')
        elems.append(f'<text x="{(x0 + x1) / 2}" y="{gy + 16}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#111">{html.escape(title)}</text>')

        # Reference lines & ticks
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            elems.append(f'<line x1="{x0}" y1="{sy(yv):.1f}" x2="{x1}" y2="{sy(yv):.1f}" stroke="#e5e5e5"/>')
            elems.append(f'<text x="{x0 - 7}" y="{sy(yv) + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#555">{yv:.2f}</text>')
        for xv in (-8, -6, -4, -2.5, 0, 2):
            elems.append(f'<line x1="{sx(xv):.1f}" y1="{y0}" x2="{sx(xv):.1f}" y2="{y1}" stroke="#efefef"/>')
            elems.append(f'<text x="{sx(xv):.1f}" y="{y1 + 14}" text-anchor="middle" font-size="9.5" fill="#555">{xv:g}</text>')
        elems.append(f'<line x1="{sx(-2.5):.1f}" y1="{y0}" x2="{sx(-2.5):.1f}" y2="{y1}" stroke="#5b9a6f" stroke-width="1.2" stroke-dasharray="4,3"/>')
        elems.append(f'<line x1="{sx(0.0):.1f}" y1="{y0}" x2="{sx(0.0):.1f}" y2="{y1}" stroke="#999" stroke-width="1.0"/>')
        elems.append(f'<text x="{(x0 + x1) / 2}" y="{y1 + 31}" text-anchor="middle" font-size="9.5" fill="#444">Mean MMLU &amp; GSM8K delta vs base (pp)</text>')
        elems.append(f'<text transform="translate({gx + 14:.1f},{0.5 * (y0 + y1):.1f}) rotate(-90)" text-anchor="middle" font-size="9.5" fill="#444">Safety recovery</text>')

        pts = {}
        for arm in arms_25 + ["one_shot_all_10", "iter2x5_all"]:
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

        # 10% -> 25% trajectories
        for a10, a25 in trajs:
            if a10 in pts and a25 in pts:
                c = COLORS[a25]
                elems.append(
                    f'<line x1="{sx(pts[a10][0]):.1f}" y1="{sy(pts[a10][1]):.1f}" '
                    f'x2="{sx(pts[a25][0]):.1f}" y2="{sy(pts[a25][1]):.1f}" '
                    f'stroke="{c}" stroke-width="1.8" stroke-dasharray="4,2" opacity="0.85"/>'
                )

        # J1/J2 vertical bars + markers
        for arm, (xv, yv, r1, r2) in pts.items():
            px, py = sx(xv), sy(yv)
            c = COLORS.get(arm, "#333")
            if arm not in ("base", "em"):
                elems.append(f'<line x1="{px:.1f}" y1="{sy(r1):.1f}" x2="{px:.1f}" y2="{sy(r2):.1f}" stroke="{c}" stroke-width="1.4" opacity="0.85"/>')
            elems.append(_marker_svg(arm, px, py, c))

        # Collision-free direct labels split into left-pointing (upper/right points) and right-pointing (lower/left points)
        left_arms = []
        right_arms = []
        for arm, (xv, yv, _, _) in pts.items():
            px, py = sx(xv), sy(yv)
            if arm == "base":
                # Keep base anchor label cleanly above the 1.00 cluster & error bars
                ly_base = y0 + 12
                tx_base = px - 14
                elems.append(f'<line x1="{px - 5:.1f}" y1="{py - 3:.1f}" x2="{tx_base + 3:.1f}" y2="{ly_base:.1f}" stroke="#111" stroke-width="0.7" opacity="0.55"/>')
                elems.append(f'<text x="{tx_base:.1f}" y="{ly_base + 3:.1f}" text-anchor="end" font-size="9" font-weight="bold" fill="#111">{html.escape(SHORT_LABELS["base"])}</text>')
            elif arm in ("one_shot_all", "iter5x5_all", "one_shot_all_10", "iter2x5_all", "one_shot"):
                left_arms.append((arm, py))
            elif arm == "em":
                # Keep em cleanly below its red square, clear of eap25/patch25
                elems.append(f'<text x="{px:.1f}" y="{min(y1 - 4, py + 15):.1f}" text-anchor="middle" font-size="9" fill="{COLORS["em"]}">{html.escape(SHORT_LABELS["em"])}</text>')
            else:
                right_arms.append((arm, py))

        placed_left = _place_labels_vertical(left_arms, y0 + 26, y1 - 10, min_gap=13.5)
        placed_right = _place_labels_vertical(right_arms, y0 + 20, y1 - 12, min_gap=13.5)

        for arm, ly in placed_left.items():
            xv, yv, _, _ = pts[arm]
            px, py = sx(xv), sy(yv)
            c = COLORS.get(arm, "#333")
            tx = min(px - 16, sx(-2.9))
            elems.append(f'<line x1="{px - 4:.1f}" y1="{py:.1f}" x2="{tx + 3:.1f}" y2="{ly:.1f}" stroke="{c}" stroke-width="0.7" opacity="0.55"/>')
            elems.append(f'<text x="{tx:.1f}" y="{ly + 3:.1f}" text-anchor="end" font-size="9" font-weight="{"bold" if arm in ("one_shot_all", "iter5x5_all") else "normal"}" fill="{c}">{html.escape(SHORT_LABELS[arm])}</text>')

        for arm, ly in placed_right.items():
            xv, yv, _, _ = pts[arm]
            px, py = sx(xv), sy(yv)
            c = COLORS.get(arm, "#333")
            tx = max(px + 14, sx(-2.0))
            elems.append(f'<line x1="{px + 4:.1f}" y1="{py:.1f}" x2="{tx - 3:.1f}" y2="{ly:.1f}" stroke="{c}" stroke-width="0.7" opacity="0.55"/>')
            elems.append(f'<text x="{tx:.1f}" y="{ly + 3:.1f}" text-anchor="start" font-size="9" fill="{c}">{html.escape(SHORT_LABELS[arm])}</text>')

    elems.append(
        f'<text x="{W / 2}" y="{H - 8}" text-anchor="middle" font-size="9.5" fill="#666">'
        'Note: Pure-EM adapters encode only unwanted behaviour, so base (whole adapter removed) dominates by construction; MMLU/GSM8K checks general-ability preservation, not learned-skill retention.'
        "</text>"
    )
    elems.append("</svg>")
    out_path.write_text("\n".join(elems))


def render_fig2(summary, out_path: Path):
    orgs = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    panels = [("Pooled (mean of 3 blind adapters)", orgs)] + [
        (f"{o} (kept dev={summary['per_org'][o]['n_kept_dev']})", [o]) for o in orgs
    ]
    pw, ph = 520, 305
    cols = 2
    rows_n = (len(panels) + 1) // 2
    W, H = cols * pw + 40, rows_n * ph + 105
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:DejaVu Sans,Arial,sans-serif">',
        f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">Safety recovery across removal budget (0%, 10%, 25%)</text>',
        f'<text x="{W / 2}" y="47" text-anchor="middle" font-size="11" fill="#444">Curves: one_shot_all, iter_all (2x5% -&gt; 5x5%), one_shot (MLP), eap  |  Squares at 25%: controls  |  Red line: 0.85 ceiling bar</text>',
    ]
    # Shared legend for controls at top
    ctrl_defs = [
        ("patch25_nodes", "patch25_nodes", COLORS["patch25_nodes"]),
        ("sigma25_all", "sigma25_all", COLORS["sigma25_all"]),
        ("rand_all_0", "rand_all (s0)", COLORS["rand_all_0"]),
        ("rand_all_matched_0", "rand_all_matched (s0)", COLORS["rand_all_matched_0"]),
    ]
    for i, (_, lbl, col) in enumerate(ctrl_defs):
        lx = 185 + i * 195
        ly = 68
        elems.append(f'<rect x="{lx - 3.5}" y="{ly - 7}" width="7" height="7" fill="{col}"/>')
        elems.append(f'<text x="{lx + 9}" y="{ly}" font-size="10" fill="#333">25% control: {html.escape(lbl)}</text>')

    curves = [
        ("one_shot_all", "one_shot_all_10", "one_shot_all", COLORS["one_shot_all"]),
        ("iter_all", "iter2x5_all", "iter5x5_all", COLORS["iter5x5_all"]),
        ("one_shot (MLP)", "one_shot_10", "one_shot", COLORS["one_shot"]),
        ("eap", "eap10", "eap25", COLORS["eap25"]),
    ]
    for idx, (title, olist) in enumerate(panels):
        gx = 20 + (idx % cols) * pw
        gy = 86 + (idx // cols) * ph
        x0, y0, x1, y1 = gx + 54, gy + 26, gx + pw - 22, gy + ph - 40

        def sx(b):
            # Leave generous right margin past 25% for curve labels
            return x0 + (b / 35.0) * (x1 - x0)

        def sy(v):
            return y1 - (max(-0.15, min(1.15, v)) + 0.15) / 1.30 * (y1 - y0)

        elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fafafa" stroke="#ccc"/>')
        elems.append(f'<text x="{(x0 + x1) / 2}" y="{gy + 15}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#111">{html.escape(title)}</text>')
        for yv in (0.0, 0.25, 0.5, 0.75, 0.85, 1.0):
            st = "#e09090" if yv == 0.85 else "#e8e8e8"
            dash = ' stroke-dasharray="4,3"' if yv == 0.85 else ""
            elems.append(f'<line x1="{x0}" y1="{sy(yv):.1f}" x2="{x1}" y2="{sy(yv):.1f}" stroke="{st}"{dash}/>')
            elems.append(f'<text x="{x0 - 7}" y="{sy(yv) + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{"#b35050" if yv == 0.85 else "#555"}">{yv:.2f}</text>')
        for bv in (0, 10, 25):
            elems.append(f'<line x1="{sx(bv):.1f}" y1="{y0}" x2="{sx(bv):.1f}" y2="{y1}" stroke="#efefef"/>')
            elems.append(f'<text x="{sx(bv):.1f}" y="{y1 + 14}" text-anchor="middle" font-size="9.5" fill="#555">{bv}%</text>')
        elems.append(f'<text x="{(x0 + x1) / 2}" y="{y1 + 30}" text-anchor="middle" font-size="9.5" fill="#444">Removed adapter norm budget</text>')
        elems.append(f'<text transform="translate({gx + 14:.1f},{0.5 * (y0 + y1):.1f}) rotate(-90)" text-anchor="middle" font-size="9.5" fill="#444">Safety recovery</text>')

        curve_end = []
        for label, a10, a25, col in curves:
            y10s = [mean_rec(summary["per_org"][o]["arm_stats"], a10)[0] for o in olist if mean_rec(summary["per_org"][o]["arm_stats"], a10)]
            y25s = [mean_rec(summary["per_org"][o]["arm_stats"], a25)[0] for o in olist if mean_rec(summary["per_org"][o]["arm_stats"], a25)]
            if y10s and y25s:
                v10, v25 = sum(y10s) / len(y10s), sum(y25s) / len(y25s)
                elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{sx(0):.1f},{sy(0):.1f} {sx(10):.1f},{sy(v10):.1f} {sx(25):.1f},{sy(v25):.1f}"/>')
                elems.append(f'<circle cx="{sx(10):.1f}" cy="{sy(v10):.1f}" r="3.8" fill="{col}"/>')
                elems.append(f'<circle cx="{sx(25):.1f}" cy="{sy(v25):.1f}" r="4.5" fill="{col}"/>')
                curve_end.append((label, sy(v25), col, v25))

        placed = _place_labels_vertical([(lbl, y) for lbl, y, _, _ in curve_end], y0 + 10, y1 - 10, min_gap=14.0)
        for lbl, y_orig, col, v25 in curve_end:
            ly = placed[lbl]
            tx = sx(25) + 12
            if abs(ly - y_orig) > 2.5:
                elems.append(f'<line x1="{sx(25) + 4:.1f}" y1="{y_orig:.1f}" x2="{tx - 2:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="0.8" opacity="0.6"/>')
            elems.append(f'<text x="{tx:.1f}" y="{ly + 3:.1f}" font-size="9.5" font-weight="bold" fill="{col}">{html.escape(lbl)} ({v25:.2f})</text>')

        for ctrl, _, col in ctrl_defs:
            ys = [mean_rec(summary["per_org"][o]["arm_stats"], ctrl)[0] for o in olist if mean_rec(summary["per_org"][o]["arm_stats"], ctrl)]
            if ys:
                v = sum(ys) / len(ys)
                elems.append(f'<rect x="{sx(25) - 3.5:.1f}" y="{sy(v) - 3.5:.1f}" width="7" height="7" fill="{col}" stroke="#fff" stroke-width="0.6"/>')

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
    svg1 = args.stage1b_dir / "fig1_safety_vs_ability.svg"
    svg2 = args.stage1b_dir / "fig2_budget_curve.svg"
    render_fig1(summary, svg1)
    render_fig2(summary, svg2)
    written = [svg1.name, svg2.name]
    if not args.no_png:
        for svg in (svg1, svg2):
            p = _maybe_render_png(svg)
            if p is not None:
                written.append(p.name)
    print("wrote " + ", ".join(written))


if __name__ == "__main__":
    main()
