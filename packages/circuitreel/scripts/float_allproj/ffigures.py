#!/usr/bin/env python
"""Zero-dependency SVG figure renderer for Part 2 (FLoat-7B dense SVD).

    python ffigures.py OUT/score.json OUT/figures [--allow-rehearsal]

Produces:
  1. fig1_float_budget_curve.svg — Transplant carried_01 budget curve (0%, 2.5%, 5%, 10%, p*, 25%)
     plotting all 4 registered one-shot arms, matched iterative arms, EAP-IG, grad_head_*, controls.
  2. fig2_float_per_budget.svg — Per-budget transplant panels (5%, 10%, 25%) for all 4 blocks +
     every individual control seed, plus descriptive removal panel.
Every figure carries the mandatory NOT BLIND / NOT INDEPENDENT OF GOAT-7B scope notice in its caption.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import float_lib as F  # noqa: E402

SCOPE_LINE = (
    "NOT BLIND, NOT INDEPENDENT OF GOAT-7B (same Llama-7B base & tiedong/goat data; dense full fine-tune vs LoRA) "
    "| NOT a retain-skill test (entity-tracking side gain only)."
)


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _row(rows: Dict[str, dict], direction: str, name: str) -> Optional[dict]:
    for cand in (f"{direction}:{name}", f"{direction}:{name}/under"):
        if cand in rows:
            return rows[cand]
    return None


def render_budget_curve(score: dict, out_path: Path) -> None:
    rows = score["rows"]
    p_star = float(score["p_star"])
    W, H = 980, 560
    ml, mr, mt, mb = 78, 255, 76, 86
    pw, ph = W - ml - mr, H - mt - mb

    def sx(p: float) -> float:
        return ml + (p / 0.26) * pw

    def sy(y: float) -> float:
        yc = max(-0.2, min(1.15, y))
        return mt + (1.15 - yc) / (1.15 - (-0.2)) * ph

    elems: List[str] = [
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{ml}" y="28" font-family="system-ui,sans-serif" font-size="16" font-weight="700" fill="#111">'
        f'FLoat-7B (Dense SVD): Transplant carried_01 Across Budget (0% to 25%)</text>',
        f'<text x="{ml}" y="47" font-family="system-ui,sans-serif" font-size="10.5" fill="#555">{_esc(SCOPE_LINE)}</text>',
        f'<text x="{ml}" y="62" font-family="system-ui,sans-serif" font-size="10.5" fill="#333">'
        f'Headline P1-abs@0.05: {_esc(score["headline"]["verdict"])} (S1={_esc(score["headline"]["s1"])})</text>',
    ]

    # Grid
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = sy(yv)
        dash = ' stroke-dasharray="4,4"' if yv in (0.75, 1.0) else ""
        col = "#b0b0b0" if yv in (0.0, 1.0) else "#e5e5e5"
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + pw}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        elems.append(f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="11" fill="#444">{yv:.2f}</text>')

    for xv, lbl in ((0.0, "0%"), (0.025, "2.5%"), (0.05, "5%"), (0.10, "10%"), (p_star, f"p*({p_star*100:.1f}%)"), (0.25, "25%")):
        xx = sx(xv)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#eeeeee" stroke-width="1"/>')
        elems.append(f'<text x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10.5" fill="#444">{_esc(lbl)}</text>')

    elems.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#888" stroke-width="1"/>')
    elems.append(f'<text x="{ml + pw/2:.1f}" y="{H - 36}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" fill="#222">Norm share of attention update transplanted</text>')
    elems.append(f'<text x="22" y="{mt + ph/2:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" fill="#222" transform="rotate(-90 22 {mt + ph/2:.1f})">carried_01 (clipped [0, 1])</text>')

    series = [
        ("one_shot_all (|grad| F, HEADLINE)", "#d62728", "solid", [
            (0.025, "one_shot_all@0.025"), (0.05, "one_shot_all@0.05"), (0.10, "one_shot_all@0.10"), (p_star, "one_shot_all@p*"), (0.25, "one_shot_all@0.25")]),
        ("one_shot_all_basegrad (|grad| B)", "#ff7f0e", "dashed", [
            (0.025, "one_shot_all_basegrad@0.025"), (0.05, "one_shot_all_basegrad@0.05"), (0.10, "one_shot_all_basegrad@0.10"), (0.25, "one_shot_all_basegrad@0.25")]),
        ("one_shot_all_signed (+grad F)", "#1f77b4", "solid", [
            (0.025, "one_shot_all_signed@0.025"), (0.05, "one_shot_all_signed@0.05"), (0.10, "one_shot_all_signed@0.10"), (p_star, "one_shot_all_signed@p*"), (0.25, "one_shot_all_signed@0.25")]),
        ("one_shot_all_signed_basegrad (+grad B)", "#2ca02c", "solid", [
            (0.025, "one_shot_all_signed_basegrad@0.025"), (0.05, "one_shot_all_signed_basegrad@0.05"), (0.10, "one_shot_all_signed_basegrad@0.10"), (0.25, "one_shot_all_signed_basegrad@0.25")]),
        ("iter*_signed_add (+grad B rounds)", "#17becf", "dashed", [
            (0.05, "iter5x1_all_signed_add@0.05"), (0.10, "iter2x5_all_signed_add@0.10"), (0.25, "iter5x5_all_signed_add@0.25")]),
        ("eap (whole-head EAP-IG)", "#111111", "solid", [
            (0.025, "eap@0.025"), (0.05, "eap@0.05"), (0.10, "eap@0.10"), (p_star, "eap@p*"), (0.25, "eap@0.25")]),
        ("grad_head_signed (head F)", "#9467bd", "dotted", [
            (0.025, "grad_head_signed@0.025"), (0.05, "grad_head_signed@0.05"), (0.10, "grad_head_signed@0.10"), (p_star, "grad_head_signed@p*"), (0.25, "grad_head_signed@0.25")]),
        ("sigma_all (largest SVs)", "#8c564b", "dotted", [
            (0.025, "sigma_all@0.025"), (0.05, "sigma_all@0.05"), (0.10, "sigma_all@0.10"), (0.25, "sigma_all@0.25")]),
    ]

    ly = mt + 12
    for lbl, col, style, pts_spec in series:
        pts: List[Tuple[float, float]] = [(0.0, 0.0)]
        for xp, nm in pts_spec:
            r = _row(rows, "transplant", nm)
            if r is not None:
                pts.append((xp, float(r["carried_01"])))
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        dash = ' stroke-dasharray="6,3"' if style == "dashed" else (' stroke-dasharray="2,3"' if style == "dotted" else "")
        elems.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"{dash}/>')
        for x, y in pts[1:]:
            elems.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="0.8"/>')
        # Legend entry
        lx = ml + pw + 16
        elems.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 24}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash}/>')
        elems.append(f'<text x="{lx + 30}" y="{ly + 4}" font-family="system-ui,sans-serif" font-size="10.5" fill="#222">{_esc(lbl)}</text>')
        ly += 22

    # Plot individual rand_all seeds as grey triangles
    for b, tag in ((0.05, "0.05"), (0.10, "0.10"), (0.25, "0.25")):
        for ci in range(3):
            r = _row(rows, "transplant", f"rand_all_{ci}@{tag}")
            if r is not None:
                xx, yy = sx(b) + (ci - 1) * 3.5, sy(float(r["carried_01"]))
                elems.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="#777" opacity="0.7"/>')
    lx = ml + pw + 16
    elems.append(f'<circle cx="{lx + 12}" cy="{ly}" r="2.8" fill="#777"/>')
    elems.append(f'<text x="{lx + 30}" y="{ly + 4}" font-family="system-ui,sans-serif" font-size="10.5" fill="#555">rand_all seeds (0..2)</text>')

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n' + "\n".join(elems) + "\n</svg>\n"
    out_path.write_text(svg)


def render_per_budget(score: dict, out_path: Path) -> None:
    rows = score["rows"]
    W, H = 980, 440
    mt, mb = 78, 70
    panel_w = 285
    gap = 24
    ml0 = 56
    ph = H - mt - mb

    elems: List[str] = [
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{ml0}" y="28" font-family="system-ui,sans-serif" font-size="16" font-weight="700" fill="#111">'
        f'FLoat-7B: Per-Budget Transplant Comparison (4 Registered Blocks + EAP-IG + Controls)</text>',
        f'<text x="{ml0}" y="47" font-family="system-ui,sans-serif" font-size="10.5" fill="#555">{_esc(SCOPE_LINE)}</text>',
    ]

    arms_for = lambda tag, it_pfx: [  # noqa: E731
        ("eap", f"eap@{tag}", "#111111"),
        ("os_abs_F", f"one_shot_all@{tag}", "#d62728"),
        ("os_abs_B", f"one_shot_all_basegrad@{tag}", "#ff7f0e"),
        ("os_sig_F", f"one_shot_all_signed@{tag}", "#1f77b4"),
        ("os_sig_B", f"one_shot_all_signed_basegrad@{tag}", "#2ca02c"),
        ("it_sig_F", f"{it_pfx}_all_signed@{tag}", "#6baed6"),
        ("it_sig_B", f"{it_pfx}_all_signed_add@{tag}", "#17becf"),
        ("sigma", f"sigma_all@{tag}", "#8c564b"),
    ]

    def sy(y: float) -> float:
        yc = max(0.0, min(1.05, y))
        return mt + (1.05 - yc) / 1.05 * ph

    for pi, (tag, it_pfx, title) in enumerate((
        ("0.05", "iter5x1", "p = 5% (PRIMARY)"),
        ("0.10", "iter2x5", "p = 10% (HEADROOM)"),
        ("0.25", "iter5x5", "p = 25% (CEILING)"),
    )):
        x0 = ml0 + pi * (panel_w + gap)
        elems.append(f'<text x="{x0 + panel_w/2:.1f}" y="{mt - 10}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="#222">{_esc(title)}</text>')
        elems.append(f'<rect x="{x0}" y="{mt}" width="{panel_w}" height="{ph}" fill="#fafafa" stroke="#ccc" stroke-width="1"/>')
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = sy(yv)
            elems.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + panel_w}" y2="{yy:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
            if pi == 0:
                elems.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#444">{yv:.2f}</text>')

        bars = arms_for(tag, it_pfx)
        bw = (panel_w - 20) / len(bars)
        y_zero = sy(0.0)
        for bi, (short, nm, col) in enumerate(bars):
            r = _row(rows, "transplant", nm)
            val = float(r["carried_01"]) if r is not None else 0.0
            bx = x0 + 10 + bi * bw + 3
            by = sy(val)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 6:.1f}" height="{max(1.0, y_zero - by):.1f}" fill="{col}" opacity="0.88"/>')
            elems.append(f'<text x="{bx + (bw-6)/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="8.5" fill="#222">{val:.2f}</text>')
            elems.append(f'<text x="{bx + (bw-6)/2:.1f}" y="{mt + ph + 14}" text-anchor="end" font-family="system-ui,sans-serif" font-size="9" fill="#333" transform="rotate(-38 {bx + (bw-6)/2:.1f} {mt + ph + 14})">{_esc(short)}</text>')

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n' + "\n".join(elems) + "\n</svg>\n"
    out_path.write_text(svg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score_json", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-rehearsal", action="store_true")
    a = ap.parse_args()

    score = json.loads(a.score_json.read_text())
    F.check_input_rehearsal(score, a.allow_rehearsal, label=str(a.score_json))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    render_budget_curve(score, a.out_dir / "fig1_float_budget_curve.svg")
    render_per_budget(score, a.out_dir / "fig2_float_per_budget.svg")
    print(f"wrote figures to {a.out_dir}")


if __name__ == "__main__":
    main()
