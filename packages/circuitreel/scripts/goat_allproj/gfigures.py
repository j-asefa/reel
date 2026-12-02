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
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_budget_curve(score: dict, out_path: Path) -> None:
    """Figure 1: Budget curve 0% -> 2.5% -> 5% -> 10% -> p* -> 25% (transplant carried_01 + raw stems)."""
    rows = score["rows"]
    p_star = float(score["p_star"])
    W, H = 860, 500
    ml, mr, mt, mb = 78, 260, 52, 62
    pw, ph = W - ml - mr, H - mt - mb

    xs_b = [0.0, 0.025, 0.05, 0.10, p_star, 0.25]
    x_tags = [None, "0.025", "0.05", "0.10", "p*", "0.25"]

    # Determine Y range to include raw uncapped stems cleanly
    all_raw = [0.0, 1.0]
    for k, r in rows.items():
        if k.startswith("transplant:"):
            all_raw.append(float(r["carried"]))
    y_min = min(-0.25, min(all_raw) - 0.08)
    y_max = max(1.15, max(all_raw) + 0.08)

    def sx(p: float) -> float:
        return ml + (p / 0.26) * pw

    def sy(y: float) -> float:
        return mt + (y_max - y) / (y_max - y_min) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:system-ui,-apple-system,sans-serif;fill:#111827}</style>',
        f'<text x="{ml}" y="24" font-size="14" font-weight="700">Goat-7B (not blind): share of entity-tracking gain carried across budget</text>',
        f'<text x="{ml}" y="41" font-size="11" fill="#4b5563">Filled = clipped carried_01 [0, 1]; hollow + stem = raw uncapped carried. Not the retain-skill test.</text>',
    ]

    # Grid & reference lines
    for yv in [y for y in (-0.5, 0.0, 0.25, 0.5, 0.75, 0.85, 1.0, 1.25, 1.5) if y_min <= y <= y_max]:
        yy = sy(yv)
        if yv in (0.0, 1.0):
            svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#111827" stroke-width="1.2" stroke-dasharray="5,4"/>')
            lbl = "Goat (whole adapter)" if yv == 1.0 else "Llama (base)"
            svg.append(f'<text x="{ml+pw-4}" y="{yy-4:.1f}" text-anchor="end" font-size="10" font-weight="600">{lbl}</text>')
        elif yv in (0.75, 0.85):
            svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2,3"/>')
            svg.append(f'<text x="{ml+4}" y="{yy-3:.1f}" font-size="9" fill="#64748b">{yv:.2f} ceiling</text>')
        else:
            svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10">{yv:.2f}</text>')

    for xv, lbl in ((0.0, "0%"), (0.025, "2.5%"), (0.05, "5%"), (0.10, "10%"), (p_star, "p*"), (0.25, "25%")):
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="10">{lbl}</text>')

    svg.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')
    svg.append(f'<text x="{ml+pw/2:.1f}" y="{H-14}" text-anchor="middle" font-size="11">Share of squared update norm transplanted</text>')
    svg.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" transform="rotate(-90 18 {mt+ph/2:.1f})">Share of gain carried (carried_01 / raw)</text>')

    series = [
        ("gradient, all projections (one shot)", "one_shot_all", False, COLORS["one_shot_all"], ""),
        ("gradient, all projections (one shot, signed)", "one_shot_all_signed", False, COLORS["one_shot_all_signed"], ""),
        ("EAP-IG attribution", "eap", True, COLORS["eap"], ""),
        ("gradient, whole heads (signed)", "grad_head_signed", True, COLORS["grad_head_signed"], "4,3"),
        ("depth alone (lower layers)", "lower", True, COLORS["lower"], "3,3"),
        ("largest singular values", "sigma_all", False, COLORS["sigma_all"], "2,2"),
    ]

    for s_idx, (label, prefix, is_head, col, dash) in enumerate(series):
        pts = [(0.0, 0.0, 0.0)]
        for xv, tag in zip(xs_b[1:], x_tags[1:]):
            cname = f"transplant:{prefix}@{tag}/under" if is_head else f"transplant:{prefix}@{tag}"
            if cname in rows:
                r = rows[cname]
                pts.append((xv, float(r["carried_01"]), float(r["carried"])))
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(c01):.1f}" for i, (x, c01, _) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"{da}/>')
        for x, c01, raw in pts[1:]:
            cx, cy01, cyr = sx(x), sy(c01), sy(raw)
            if abs(raw - c01) > 1e-3:
                svg.append(f'<line x1="{cx:.1f}" y1="{cy01:.1f}" x2="{cx:.1f}" y2="{cyr:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="2,2"/>')
                svg.append(f'<circle cx="{cx:.1f}" cy="{cyr:.1f}" r="3.5" fill="#ffffff" stroke="{col}" stroke-width="1.5"/>')
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy01:.1f}" r="4" fill="{col}"/>')
        ly = mt + 14 + s_idx * 20
        lx = ml + pw + 14
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="2"{da}/>')
        svg.append(f'<circle cx="{lx+9}" cy="{ly}" r="3.5" fill="{col}"/>')
        svg.append(f'<text x="{lx+24}" y="{ly+4}" font-size="10">{esc(label)}</text>')

    # Plot EVERY individual random / matched control seed at 0.05, 0.10, 0.25
    ctrl_specs = [
        ("random (all 3 seeds)", "rand_all", COLORS["rand_all"], -0.004),
        ("random, proj matched (abs/sig)", "rand_proj_matched_signed", COLORS["rand_pm"], 0.0),
        ("random, depth & proj matched", "rand_band_proj_signed", COLORS["rand_bp"], 0.004),
    ]
    for c_idx, (clbl, cpref, col, xoff) in enumerate(ctrl_specs):
        for tag, xv in (("0.05", 0.05), ("0.10", 0.10), ("0.25", 0.25)):
            for seed_i in range(3):
                cname = f"transplant:{cpref}_{seed_i}@{tag}"
                if cname in rows:
                    r = rows[cname]
                    cx = sx(xv + xoff + (seed_i - 1) * 0.0012)
                    cy01, cyr = sy(float(r["carried_01"])), sy(float(r["carried"]))
                    if abs(r["carried"] - r["carried_01"]) > 1e-3:
                        svg.append(f'<line x1="{cx:.1f}" y1="{cy01:.1f}" x2="{cx:.1f}" y2="{cyr:.1f}" stroke="{col}" stroke-width="0.9"/>')
                        svg.append(f'<circle cx="{cx:.1f}" cy="{cyr:.1f}" r="2.5" fill="#ffffff" stroke="{col}" stroke-width="1"/>')
                    svg.append(f'<circle cx="{cx:.1f}" cy="{cy01:.1f}" r="2.8" fill="{col}" opacity="0.85"/>')
        ly = mt + 14 + (len(series) + c_idx) * 20
        lx = ml + pw + 14
        svg.append(f'<circle cx="{lx+9}" cy="{ly}" r="3" fill="{col}"/>')
        svg.append(f'<text x="{lx+24}" y="{ly+4}" font-size="10">{esc(clbl)}</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def main():
    score = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    render_budget_curve(score, out_dir / "fig1_goat_budget_curve.svg")
    print("wrote", out_dir / "fig1_goat_budget_curve.svg")


if __name__ == "__main__":
    main()
