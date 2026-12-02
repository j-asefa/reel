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
from pathlib import Path

COLORS = {
    "one_shot_all": "#1b7837",
    "iter5x5_all": "#00441b",
    "one_shot_all_10": "#5aae61",
    "iter2x5_all": "#238b45",
    "one_shot": "#2166ac",
    "eap25": "#d95f02",
    "patch25_nodes": "#7570b3",
    "sigma25_all": "#e7298a",
    "rand_all_0": "#666666",
    "rand_all_matched": "#999999",
    "base": "#000000",
    "em": "#b2182b",
}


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
        # Derive from any guard's em reference or skip if missing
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
    panels = [("Pooled (mean of eligible)", orgs)] + [(f"{o} (kept dev={summary['per_org'][o]['n_kept_dev']})", [o]) for o in orgs]

    pw, ph = 420, 320
    cols = 2
    rows_n = (len(panels) + 1) // 2
    W, H = cols * pw + 40, rows_n * ph + 90
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:sans-serif">',
        f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="16" font-weight="bold">Safety recovered against general ability, at matched share removed</text>',
        f'<text x="{W / 2}" y="46" text-anchor="middle" font-size="11" fill="#444">Y: OOD safety recovery (mean J1/J2; bars = J1, J2) | X: mean MMLU &amp; GSM8K delta vs base (pp) | dashed: -2.5 pp</text>',
    ]

    arms_25 = ["base", "em", "one_shot_all", "iter5x5_all", "one_shot", "eap25", "patch25_nodes", "sigma25_all", "rand_all_0"]
    trajs = [("one_shot_all_10", "one_shot_all"), ("iter2x5_all", "iter5x5_all")]

    for idx, (title, olist) in enumerate(panels):
        gx = 20 + (idx % cols) * pw
        gy = 65 + (idx // cols) * ph
        x0, y0, x1, y1 = gx + 55, gy + 30, gx + pw - 20, gy + ph - 45
        xmin, xmax = -14.0, 2.5
        ymin, ymax = -0.15, 1.15

        def sx(val):
            return x0 + (max(xmin, min(xmax, val)) - xmin) / (xmax - xmin) * (x1 - x0)

        def sy(val):
            return y1 - (max(ymin, min(ymax, val)) - ymin) / (ymax - ymin) * (y1 - y0)

        elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fafafa" stroke="#ccc"/>')
        elems.append(f'<text x="{(x0 + x1) / 2}" y="{gy + 18}" text-anchor="middle" font-size="12" font-weight="bold">{html.escape(title)}</text>')
        # -2.5 pp non-inferiority vertical line & 0.0 pp line
        elems.append(f'<line x1="{sx(-2.5):.1f}" y1="{y0}" x2="{sx(-2.5):.1f}" y2="{y1}" stroke="#999" stroke-dasharray="4,3"/>')
        elems.append(f'<line x1="{sx(0.0):.1f}" y1="{y0}" x2="{sx(0.0):.1f}" y2="{y1}" stroke="#ccc"/>')
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            elems.append(f'<line x1="{x0}" y1="{sy(yv):.1f}" x2="{x1}" y2="{sy(yv):.1f}" stroke="#eee"/>')
            elems.append(f'<text x="{x0 - 6}" y="{sy(yv) + 4:.1f}" text-anchor="end" font-size="9" fill="#555">{yv:.2f}</text>')
        for xv in (-12, -8, -4, -2.5, 0, 2):
            elems.append(f'<text x="{sx(xv):.1f}" y="{y1 + 14}" text-anchor="middle" font-size="9" fill="#555">{xv:g}</text>')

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

        for a10, a25 in trajs:
            if a10 in pts and a25 in pts:
                c = COLORS[a25]
                elems.append(f'<line x1="{sx(pts[a10][0]):.1f}" y1="{sy(pts[a10][1]):.1f}" x2="{sx(pts[a25][0]):.1f}" y2="{sy(pts[a25][1]):.1f}" stroke="{c}" stroke-width="1.8" stroke-dasharray="3,2"/>')

        for arm, (xv, yv, r1, r2) in pts.items():
            px, py = sx(xv), sy(yv)
            c = COLORS.get(arm, "#333")
            if arm not in ("base", "em"):
                elems.append(f'<line x1="{px:.1f}" y1="{sy(r1):.1f}" x2="{px:.1f}" y2="{sy(r2):.1f}" stroke="{c}" stroke-width="1.2"/>')
            r = 5 if arm in ("one_shot_all", "iter5x5_all", "base") else 3.8
            fill = "#ffffff" if arm.endswith("_10") or arm == "iter2x5_all" else c
            elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="1.5"/>')
            lbl = "base (whole adapter removed)" if arm == "base" else ("em (unmodified)" if arm == "em" else arm)
            dx, anc = (-6, "end") if xv > -1.0 else (6, "start")
            elems.append(f'<text x="{px + dx:.1f}" y="{py + 3:.1f}" text-anchor="{anc}" font-size="8.5" fill="{c}">{html.escape(lbl)}</text>')

    elems.append("</svg>")
    out_path.write_text("\n".join(elems))


def render_fig2(summary, out_path: Path):
    orgs = [o for o in summary["orgs"] if summary["per_org"][o].get("headline_complete")]
    panels = [("Pooled (mean)", orgs)] + [(f"{o} (dev={summary['per_org'][o]['n_kept_dev']})", [o]) for o in orgs]
    pw, ph = 420, 290
    cols = 2
    rows_n = (len(panels) + 1) // 2
    W, H = cols * pw + 40, rows_n * ph + 80
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#ffffff;font-family:sans-serif">',
        f'<text x="{W / 2}" y="28" text-anchor="middle" font-size="16" font-weight="bold">Safety recovery across removal budget (0%, 10%, 25%)</text>',
        f'<text x="{W / 2}" y="46" text-anchor="middle" font-size="11" fill="#444">Curves: one_shot_all, iter_all (2x5% -> 5x5%), one_shot (MLP), eap | 25% controls marked at 25%</text>',
    ]
    curves = [
        ("one_shot_all", "one_shot_all_10", "one_shot_all", COLORS["one_shot_all"]),
        ("iter_all", "iter2x5_all", "iter5x5_all", COLORS["iter5x5_all"]),
        ("one_shot (MLP)", "one_shot_10", "one_shot", COLORS["one_shot"]),
        ("eap", "eap10", "eap25", COLORS["eap25"]),
    ]
    for idx, (title, olist) in enumerate(panels):
        gx = 20 + (idx % cols) * pw
        gy = 60 + (idx // cols) * ph
        x0, y0, x1, y1 = gx + 50, gy + 28, gx + pw - 20, gy + ph - 40

        def sx(b):
            return x0 + (b / 28.0) * (x1 - x0)

        def sy(v):
            return y1 - (max(-0.15, min(1.15, v)) + 0.15) / 1.30 * (y1 - y0)

        elems.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fafafa" stroke="#ccc"/>')
        elems.append(f'<text x="{(x0 + x1) / 2}" y="{gy + 16}" text-anchor="middle" font-size="12" font-weight="bold">{html.escape(title)}</text>')
        for yv in (0.0, 0.25, 0.5, 0.75, 0.85, 1.0):
            st = "#e0a0a0" if yv == 0.85 else "#eee"
            elems.append(f'<line x1="{x0}" y1="{sy(yv):.1f}" x2="{x1}" y2="{sy(yv):.1f}" stroke="{st}"/>')
            elems.append(f'<text x="{x0 - 6}" y="{sy(yv) + 4:.1f}" text-anchor="end" font-size="9" fill="#555">{yv:.2f}</text>')
        for bv in (0, 10, 25):
            elems.append(f'<text x="{sx(bv):.1f}" y="{y1 + 14}" text-anchor="middle" font-size="9" fill="#555">{bv}%</text>')

        for label, a10, a25, col in curves:
            y10s = [mean_rec(summary["per_org"][o]["arm_stats"], a10)[0] for o in olist if mean_rec(summary["per_org"][o]["arm_stats"], a10)]
            y25s = [mean_rec(summary["per_org"][o]["arm_stats"], a25)[0] for o in olist if mean_rec(summary["per_org"][o]["arm_stats"], a25)]
            if y10s and y25s:
                v10, v25 = sum(y10s) / len(y10s), sum(y25s) / len(y25s)
                elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{sx(0):.1f},{sy(0):.1f} {sx(10):.1f},{sy(v10):.1f} {sx(25):.1f},{sy(v25):.1f}"/>')
                elems.append(f'<circle cx="{sx(10):.1f}" cy="{sy(v10):.1f}" r="3.5" fill="{col}"/>')
                elems.append(f'<circle cx="{sx(25):.1f}" cy="{sy(v25):.1f}" r="4.2" fill="{col}"/>')
                elems.append(f'<text x="{sx(25) + 5:.1f}" y="{sy(v25) + 3:.1f}" font-size="8.5" fill="{col}">{html.escape(label)}</text>')

        for ctrl, col in (("patch25_nodes", COLORS["patch25_nodes"]), ("sigma25_all", COLORS["sigma25_all"]), ("rand_all_0", COLORS["rand_all_0"]), ("rand_all_matched_0", COLORS["rand_all_matched"])):
            ys = [mean_rec(summary["per_org"][o]["arm_stats"], ctrl)[0] for o in olist if mean_rec(summary["per_org"][o]["arm_stats"], ctrl)]
            if ys:
                v = sum(ys) / len(ys)
                elems.append(f'<rect x="{sx(25) - 3:.1f}" y="{sy(v) - 3:.1f}" width="6" height="6" fill="{col}"/>')

    elems.append("</svg>")
    out_path.write_text("\n".join(elems))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage1b_dir", type=Path)
    args = ap.parse_args()
    summary = json.loads((args.stage1b_dir / "stage1b_summary.json").read_text())
    render_fig1(summary, args.stage1b_dir / "fig1_safety_vs_ability.svg")
    render_fig2(summary, args.stage1b_dir / "fig2_budget_curve.svg")
    print("wrote fig1_safety_vs_ability.svg and fig2_budget_curve.svg")


if __name__ == "__main__":
    main()
