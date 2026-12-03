#!/usr/bin/env python
"""Zero-dependency SVG figure renderer for Part 1 (Goat-7B) of scripts/goat_allproj/PLAN.md (Note 5).

    python gfigures.py OUT/score.json OUT_FIG_DIR

Follows PLAN.md Section 9 verbatim:
  * Horizontal dashed lines at 1.0 ("Goat (whole adapter)") and 0.0 ("Llama (base)"), plus light
    ceiling-threshold markers at 0.75 (P1/P1b) and 0.85 (P2).
  * Every individual control seed plotted (never collapsed to a mean).
  * Filled marker at clipped carried_01 connected by a thin vertical stem to a hollow marker at raw
    uncapped carried whenever raw carried > 1.0 or < 0.0.
  * Plain arm names matching Stage 1's figures where the arm is the same.
  * Two figures:
      1) fig1_goat_budget_curve.svg — budget curve 0% -> 2.5% -> 5% -> 10% -> p* (10.6%) -> 25%
      2) fig2_goat_per_budget.svg  — per-budget comparison panels (5%, 10%, 25%) with every
         registered arm & every individual control seed, plus companion removal-direction panel
         marking breaks vs non-breaking rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

COLORS = {
    "one_shot_all": "#2563eb",
    "one_shot_all_signed": "#dc2626",
    "iter_all": "#1d4ed8",
    "iter_all_signed": "#991b1b",
    "iter_all_add": "#0891b2",
    "iter_all_signed_add": "#ea580c",
    "eap": "#16a34a",
    "grad_head_signed": "#7c3aed",
    "grad_head_abs": "#a855f7",
    "lower": "#64748b",
    "sigma_all": "#ca8a04",
    "rand_all": "#94a3b8",
    "rand_pm": "#475569",
    "rand_bp": "#334155",
    "basegrad": "#db2777",
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_budget_curve(score: dict, out_path: Path) -> None:
    """Figure 1: Budget curve 0% -> 2.5% -> 5% -> 10% -> p* -> 25% (transplant carried_01 + raw stems)."""
    rows = score["rows"]
    p_star = float(score["p_star"])
    W, H = 960, 560
    ml, mr, mt, mb = 78, 320, 56, 62
    pw, ph = W - ml - mr, H - mt - mb

    xs_b = [0.0, 0.025, 0.05, 0.10, p_star, 0.25]
    x_tags = [None, "0.025", "0.05", "0.10", "p*", "0.25"]

    all_raw = [0.0, 1.0]
    for k, r in rows.items():
        if k.startswith("transplant:"):
            all_raw.append(float(r["carried"]))
    y_min = min(-0.25, min(all_raw) - 0.08)
    y_max = max(1.15, max(all_raw) + 0.08)

    def sx(p: float) -> float:
        return ml + (p / 0.265) * pw

    def sy(y: float) -> float:
        return mt + (y_max - y) / (y_max - y_min) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:system-ui,-apple-system,sans-serif;fill:#111827}</style>',
        f'<text x="{ml}" y="24" font-size="14" font-weight="700">Figure 1. Goat-7B (not blind): share of entity-tracking gain carried across budget</text>',
        f'<text x="{ml}" y="42" font-size="11" fill="#4b5563">Filled = clipped carried_01 [0, 1]; hollow + dashed stem = raw uncapped carried. Not the remove-a-behaviour-keep-a-skill test.</text>',
    ]

    for yv in [y for y in (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 0.85, 1.0, 1.25, 1.5, 1.75) if y_min <= y <= y_max]:
        yy = sy(yv)
        if yv in (0.0, 1.0):
            svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#111827" stroke-width="1.3" stroke-dasharray="5,4"/>')
            lbl = "Goat (whole adapter)" if yv == 1.0 else "Llama (base)"
            svg.append(f'<text x="{ml+pw-4}" y="{yy-4:.1f}" text-anchor="end" font-size="10" font-weight="600">{lbl}</text>')
        elif yv in (0.75, 0.85):
            svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2,3"/>')
            lbl_c = "0.75 P1 ceiling" if yv == 0.75 else "0.85 P2 ceiling"
            svg.append(f'<text x="{ml+4}" y="{yy-3:.1f}" font-size="9" fill="#64748b">{lbl_c}</text>')
        else:
            svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10">{yv:.2f}</text>')

    for xv, lbl in ((0.0, "0%"), (0.025, "2.5%"), (0.05, "5%"), (0.10, "10%"), (p_star, "p*"), (0.25, "25%")):
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        dy = 28 if lbl == "p*" else 18
        svg.append(f'<text x="{xx:.1f}" y="{mt+ph+dy}" text-anchor="middle" font-size="10">{lbl}</text>')

    svg.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')
    svg.append(f'<text x="{ml+pw/2:.1f}" y="{H-12}" text-anchor="middle" font-size="11">Share of squared update norm transplanted</text>')
    svg.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" transform="rotate(-90 18 {mt+ph/2:.1f})">Share of gain carried (carried_01 / raw)</text>')

    series = [
        ("gradient, all projections (one shot)", {t: f"one_shot_all@{t}" for t in x_tags[1:]}, COLORS["one_shot_all"], "", 0.0),
        ("gradient, all projections (one shot, signed)", {t: f"one_shot_all_signed@{t}" for t in x_tags[1:]}, COLORS["one_shot_all_signed"], "", 0.0),
        ("gradient, all projections (iterative)", {"0.05": "iter5x1_all@0.05", "0.10": "iter2x5_all@0.10", "0.25": "iter5x5_all@0.25"}, COLORS["iter_all"], "6,3", -0.0015),
        ("gradient, all projections (iterative, signed)", {"0.05": "iter5x1_all_signed@0.05", "0.10": "iter2x5_all_signed@0.10", "0.25": "iter5x5_all_signed@0.25"}, COLORS["iter_all_signed"], "6,3", -0.0015),
        ("gradient, all projections (iterative, additive)", {"0.05": "iter5x1_all_add@0.05", "0.10": "iter2x5_all_add@0.10", "0.25": "iter5x5_all_add@0.25"}, COLORS["iter_all_add"], "2,2", 0.0015),
        ("gradient, all projections (iterative, additive, signed)", {"0.05": "iter5x1_all_signed_add@0.05", "0.10": "iter2x5_all_signed_add@0.10", "0.25": "iter5x5_all_signed_add@0.25"}, COLORS["iter_all_signed_add"], "2,2", 0.0015),
        ("EAP-IG attribution", {t: f"eap@{t}/under" for t in x_tags[1:]}, COLORS["eap"], "", 0.0),
        ("gradient, whole heads (unsigned)", {t: f"grad_head_abs@{t}/under" for t in x_tags[1:]}, COLORS["grad_head_abs"], "4,3", 0.0),
        ("gradient, whole heads (signed)", {t: f"grad_head_signed@{t}/under" for t in x_tags[1:]}, COLORS["grad_head_signed"], "4,3", 0.0),
        ("depth alone (lower layers)", {t: f"lower@{t}/under" for t in ("0.025", "0.05", "0.10", "0.25")}, COLORS["lower"], "3,3", 0.0),
        ("largest singular values", {t: f"sigma_all@{t}" for t in ("0.025", "0.05", "0.10", "0.25")}, COLORS["sigma_all"], "2,2", 0.0),
    ]

    for s_idx, (label, tag_map, col, dash, xjit) in enumerate(series):
        pts = [(0.0, 0.0, 0.0)]
        for xv, tag in zip(xs_b[1:], x_tags[1:]):
            if tag in tag_map:
                cname = f"transplant:{tag_map[tag]}"
                if cname in rows:
                    r = rows[cname]
                    pts.append((xv + xjit, float(r["carried_01"]), float(r["carried"])))
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(c01):.1f}" for i, (x, c01, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.9"{da}/>')
        for x, c01, raw in pts[1:]:
            cx, cy01, cyr = sx(x), sy(c01), sy(raw)
            if abs(raw - c01) > 1e-3:
                svg.append(f'<line x1="{cx:.1f}" y1="{cy01:.1f}" x2="{cx:.1f}" y2="{cyr:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="2,2"/>')
                svg.append(f'<circle cx="{cx:.1f}" cy="{cyr:.1f}" r="3.4" fill="#ffffff" stroke="{col}" stroke-width="1.4"/>')
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy01:.1f}" r="3.8" fill="{col}"/>')
        ly = mt + 14 + s_idx * 20
        lx = ml + pw + 14
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2"{da}/>')
        svg.append(f'<circle cx="{lx+9}" cy="{ly}" r="3.3" fill="{col}"/>')
        svg.append(f'<text x="{lx+24}" y="{ly+4}" font-size="10">{esc(label)}</text>')

    ctrl_specs = [
        ("random (3 seeds)", "rand_all", COLORS["rand_all"], -0.0055),
        ("random, proj matched (abs, 3 seeds)", "rand_proj_matched_abs", "#9ca3af", -0.003),
        ("random, proj matched (signed, 3 seeds)", "rand_proj_matched_signed", COLORS["rand_pm"], 0.0),
        ("random, depth & proj matched (abs, 3 seeds)", "rand_band_proj_abs", "#6b7280", 0.003),
        ("random, depth & proj matched (signed, 3 seeds)", "rand_band_proj_signed", COLORS["rand_bp"], 0.0055),
    ]
    for c_idx, (clbl, cpref, col, xoff) in enumerate(ctrl_specs):
        for tag, xv in (("0.05", 0.05), ("0.10", 0.10), ("0.25", 0.25)):
            for seed_i in range(3):
                cname = f"transplant:{cpref}_{seed_i}@{tag}"
                if cname in rows:
                    r = rows[cname]
                    cx = sx(xv + xoff + (seed_i - 1) * 0.0007)
                    cy01, cyr = sy(float(r["carried_01"])), sy(float(r["carried"]))
                    if abs(r["carried"] - r["carried_01"]) > 1e-3:
                        svg.append(f'<line x1="{cx:.1f}" y1="{cy01:.1f}" x2="{cx:.1f}" y2="{cyr:.1f}" stroke="{col}" stroke-width="0.8"/>')
                        svg.append(f'<circle cx="{cx:.1f}" cy="{cyr:.1f}" r="2.2" fill="#ffffff" stroke="{col}" stroke-width="0.9"/>')
                    svg.append(f'<circle cx="{cx:.1f}" cy="{cy01:.1f}" r="2.6" fill="{col}" opacity="0.85"/>')
        ly = mt + 14 + (len(series) + c_idx) * 20
        lx = ml + pw + 14
        svg.append(f'<circle cx="{lx+9}" cy="{ly}" r="2.8" fill="{col}"/>')
        svg.append(f'<text x="{lx+24}" y="{ly+4}" font-size="10">{esc(clbl)}</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def render_per_budget_panels(score: dict, out_path: Path) -> None:
    """Figure 2: 3 transplant panels (5%, 10%, 25%, every arm & every individual control seed) + removal panel."""
    rows = score["rows"]
    W, H = 1320, 760
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:system-ui,-apple-system,sans-serif;fill:#111827}</style>',
        '<text x="24" y="26" font-size="14" font-weight="700">Figure 2. Goat-7B (not blind): per-budget transplant comparisons (every individual control seed) and descriptive removal</text>',
        '<text x="24" y="44" font-size="11" fill="#4b5563">Filled = clipped carried_01 [0, 1]; hollow + stem = raw uncapped carried; removal panel: circle = non-breaking (acc &gt;= 0.661), X = breaks. Not the retain-skill test.</text>',
    ]

    # Top row: 3 transplant horizontal dot-panels (5%, 10%, 25%)
    def arm_list(tag: str):
        it = {"0.05": "iter5x1", "0.10": "iter2x5", "0.25": "iter5x5"}[tag]
        return [
            ("gradient, all proj (one shot)", [f"one_shot_all@{tag}"], COLORS["one_shot_all"]),
            ("gradient, all proj (iterative)", [f"{it}_all@{tag}"], COLORS["iter_all"]),
            ("gradient, all proj (iter, add)", [f"{it}_all_add@{tag}"], COLORS["iter_all_add"]),
            ("gradient, whole heads (unsigned)", [f"grad_head_abs@{tag}/under"], COLORS["grad_head_abs"]),
            ("EAP-IG attribution", [f"eap@{tag}/under"], COLORS["eap"]),
            ("gradient, all proj (one shot, signed)", [f"one_shot_all_signed@{tag}"], COLORS["one_shot_all_signed"]),
            ("gradient, all proj (iter, signed)", [f"{it}_all_signed@{tag}"], COLORS["iter_all_signed"]),
            ("gradient, all proj (iter, add, signed)", [f"{it}_all_signed_add@{tag}"], COLORS["iter_all_signed_add"]),
            ("gradient, all proj (basegrad, signed)", [f"one_shot_all_signed_basegrad@{tag}"], COLORS["basegrad"]),
            ("gradient, whole heads (signed)", [f"grad_head_signed@{tag}/under"], COLORS["grad_head_signed"]),
            ("random (3 seeds)", [f"rand_all_{i}@{tag}" for i in range(3)], COLORS["rand_all"]),
            ("random, proj matched (abs, 3)", [f"rand_proj_matched_abs_{i}@{tag}" for i in range(3)], "#9ca3af"),
            ("random, proj matched (signed, 3)", [f"rand_proj_matched_signed_{i}@{tag}" for i in range(3)], COLORS["rand_pm"]),
            ("largest singular values", [f"sigma_all@{tag}"], COLORS["sigma_all"]),
            ("depth alone (lower layers)", [f"lower@{tag}/under"], COLORS["lower"]),
            ("random, depth & proj (abs, 3)", [f"rand_band_proj_abs_{i}@{tag}" for i in range(3)], "#6b7280"),
            ("random, depth & proj (signed, 3)", [f"rand_band_proj_signed_{i}@{tag}" for i in range(3)], COLORS["rand_bp"]),
        ]

    panel_specs = [("0.05", "p = 5% (PRIMARY — headroom)"), ("0.10", "p = 10% (secondary — ceiling)"), ("0.25", "p = 25% (secondary — ceiling)")]
    x_min, x_max = -0.30, 1.95
    top_y, row_h = 84, 22
    panel_h = 17 * row_h + 18

    for p_idx, (tag, title) in enumerate(panel_specs):
        lbl_w = 225 if p_idx == 0 else 18
        px0 = (24 + 225) if p_idx == 0 else (24 + 225 + p_idx * 355)
        pw = 325
        svg.append(f'<text x="{px0}" y="{top_y-10}" font-size="12" font-weight="700">{esc(title)}</text>')
        svg.append(f'<rect x="{px0}" y="{top_y}" width="{pw}" height="{panel_h}" fill="none" stroke="#cbd5e1" stroke-width="1"/>')

        def sx(v: float) -> float:
            return px0 + (v - x_min) / (x_max - x_min) * pw

        for xv in (0.0, 0.5, 0.75, 0.85, 1.0, 1.5):
            xx = sx(xv)
            if xv in (0.0, 1.0):
                svg.append(f'<line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{top_y+panel_h}" stroke="#111827" stroke-width="1.1" stroke-dasharray="4,3"/>')
            elif xv in (0.75, 0.85):
                svg.append(f'<line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{top_y+panel_h}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2,2"/>')
            else:
                svg.append(f'<line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{top_y+panel_h}" stroke="#f1f5f9" stroke-width="1"/>')
            svg.append(f'<text x="{xx:.1f}" y="{top_y+panel_h+14}" text-anchor="middle" font-size="9">{xv:.2f}</text>')
        svg.append(f'<text x="{sx(0.0):.1f}" y="{top_y+panel_h+26}" text-anchor="middle" font-size="8.5" fill="#4b5563">Llama</text>')
        svg.append(f'<text x="{sx(1.0):.1f}" y="{top_y+panel_h+26}" text-anchor="middle" font-size="8.5" fill="#4b5563">Goat</text>')

        for r_idx, (albl, names, col) in enumerate(arm_list(tag)):
            yy = top_y + 14 + r_idx * row_h
            svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#f8fafc" stroke-width="1"/>')
            if p_idx == 0:
                svg.append(f'<text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5">{esc(albl)}</text>')
            for si, nm in enumerate(names):
                r = rows.get(f"transplant:{nm}")
                if not r:
                    continue
                dy = (si - (len(names) - 1) / 2.0) * 4.5 if len(names) > 1 else 0.0
                c01, raw = float(r["carried_01"]), float(r["carried"])
                x01, xr = sx(c01), sx(max(x_min, min(x_max, raw)))
                if abs(raw - c01) > 1e-3:
                    svg.append(f'<line x1="{x01:.1f}" y1="{yy+dy:.1f}" x2="{xr:.1f}" y2="{yy+dy:.1f}" stroke="{col}" stroke-width="1.1" stroke-dasharray="2,2"/>')
                    svg.append(f'<circle cx="{xr:.1f}" cy="{yy+dy:.1f}" r="3.2" fill="#ffffff" stroke="{col}" stroke-width="1.3"/>')
                rad = 3.2 if len(names) > 1 else 4.0
                svg.append(f'<circle cx="{x01:.1f}" cy="{yy+dy:.1f}" r="{rad}" fill="{col}"/>')

    # Bottom panel: Removal direction (description) accuracy across budgets marking breaks (< 0.661)
    by0, bh = 530, 185
    bx0, bw = 249, 1035
    svg.append(f'<text x="{bx0}" y="{by0-10}" font-size="12" font-weight="700">Removal direction (DESCRIPTION only): held-out accuracy across budget (breaks threshold = 0.661 dashed red; X = breaks, circle = non-breaking)</text>')
    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="#cbd5e1" stroke-width="1"/>')

    acc_min, acc_max = 0.0, 0.92

    def rsy(a: float) -> float:
        return by0 + (acc_max - a) / (acc_max - acc_min) * bh

    for av, albl, col, dash in (
        (0.8348, "Goat (0.835)", "#111827", "5,4"),
        (0.6813, "Llama (0.681)", "#111827", "5,4"),
        (0.6613, "breaks (<0.661)", "#dc2626", "3,3"),
        (0.4, "0.40", "#f1f5f9", ""),
        (0.2, "0.20", "#f1f5f9", ""),
    ):
        yy = rsy(av)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{da}/>')
        svg.append(f'<text x="{bx0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5">{esc(albl)}</text>')

    rem_budgets = [("0.025", "2.5%"), ("0.05", "5%"), ("0.10", "10%"), ("0.25", "25%")]
    rem_arms = [
        ("one_shot_all", "one_shot_all", COLORS["one_shot_all"]),
        ("one_shot_all_signed", "one_shot_all_signed", COLORS["one_shot_all_signed"]),
        ("iter_signed (rem)", "iter_rem_sig", COLORS["iter_all_signed"]),
        ("iter_signed (add)", "iter_add_sig", COLORS["iter_all_signed_add"]),
        ("eap", "eap", COLORS["eap"]),
        ("grad_head_signed", "grad_head_signed", COLORS["grad_head_signed"]),
        ("lower", "lower", COLORS["lower"]),
    ]

    for b_idx, (tag, blbl) in enumerate(rem_budgets):
        cx_base = bx0 + (b_idx + 0.5) * (bw / len(rem_budgets))
        svg.append(f'<text x="{cx_base:.1f}" y="{by0+bh+16}" text-anchor="middle" font-size="10.5" font-weight="600">{blbl}</text>')
        it = {"0.05": "iter5x1", "0.10": "iter2x5", "0.25": "iter5x5"}.get(tag)
        for a_idx, (albl, key, col) in enumerate(rem_arms):
            if key == "eap":
                nm = f"eap@{tag}/under"
            elif key == "grad_head_signed":
                nm = f"grad_head_signed@{tag}/under"
            elif key == "lower":
                nm = f"lower@{tag}/under"
            elif key == "iter_rem_sig":
                nm = f"{it}_all_signed@{tag}" if it else None
            elif key == "iter_add_sig":
                nm = f"{it}_all_signed_add@{tag}" if it else None
            else:
                nm = f"{key}@{tag}"
            if not nm or f"removal:{nm}" not in rows:
                continue
            r = rows[f"removal:{nm}"]
            xx = cx_base + (a_idx - 3) * 26
            yy = rsy(float(r["accuracy"]))
            if r["breaks"]:
                svg.append(f'<line x1="{xx-4:.1f}" y1="{yy-4:.1f}" x2="{xx+4:.1f}" y2="{yy+4:.1f}" stroke="{col}" stroke-width="2"/>')
                svg.append(f'<line x1="{xx-4:.1f}" y1="{yy+4:.1f}" x2="{xx+4:.1f}" y2="{yy-4:.1f}" stroke="{col}" stroke-width="2"/>')
            else:
                svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="{col}"/>')

    # Removal legend on left
    for a_idx, (albl, _, col) in enumerate(rem_arms):
        ly = by0 + 18 + a_idx * 22
        svg.append(f'<circle cx="40" cy="{ly}" r="4" fill="{col}"/>')
        svg.append(f'<text x="52" y="{ly+4}" font-size="10">{esc(albl)}</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def main():
    score = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    render_budget_curve(score, out_dir / "fig1_goat_budget_curve.svg")
    render_per_budget_panels(score, out_dir / "fig2_goat_per_budget.svg")
    print("wrote", out_dir / "fig1_goat_budget_curve.svg")
    print("wrote", out_dir / "fig2_goat_per_budget.svg")


if __name__ == "__main__":
    main()
