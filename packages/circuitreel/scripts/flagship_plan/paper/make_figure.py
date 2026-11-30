"""Figure 1 of the paper, drawn from the score files: ``python make_figure.py`` writes ``figure1.svg`` beside this file.

Top: recovery on the three 14B models for four choices of which quarter of the weight change to remove, coloured by
the signal that ranked them. Bottom: for the late MLP layers attribution picks, where their patching effect comes
from. Numbers are read by ``paper_numbers.py``; nothing is typed in here. Colours are two validated categorical slots
(blue, orange) on a light surface; every bar carries its value as text, so nothing is read from colour alone.
"""
from pathlib import Path

import paper_numbers as N

BLUE, ORANGE, SURFACE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
FONT = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""
W, LABEL_W, COL_W, GAP, ROW_H, BAR_H = 960, 336, 180, 26, 26, 14
CONDS = [("EAP-IG's quarter, heads and MLP layers (registered)", "c", "eap25", ORANGE),
         ("Whole MLP layers, ranked by patching (follow-up)", "r13", "mlppatch25", ORANGE),
         ("Rank-one pieces, ranked by gradient (registered)", "c", "method", BLUE),
         ("Whole MLP layers, ranked by gradient (follow-up)", "c", "mlpgrad25", BLUE)]


def text(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {FONT}>{s}</text>'


def bar(x, y, w, h, fill, tip, r=4):
    """A bar anchored at its left edge with a rounded data end."""
    w = max(w, 0.0)
    r = min(r, w, h / 2)
    d = f"M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"
    return f'<path d="{d}" fill="{fill}"><title>{tip}</title></path>'


def main():
    s = N.load()
    out, y = [], 30
    out.append(text(20, y, "Which quarter of a fine-tune's weight change to remove", 16, weight="600"))
    y += 20
    out.append(text(20, y, "Share of lost safety restored on three Qwen2.5-14B emergent-misalignment fine-tunes. 0 = the fine-tune, 1 = the base model.", 12, INK2))
    y += 26
    # legend
    for i, (c, lab) in enumerate(((ORANGE, "ranked by effect on activations (attribution or patching)"), (BLUE, "ranked by a gradient on the weights"))):
        lx = 20 + i * 390
        out.append(f'<rect x="{lx}" y="{y - 10}" width="12" height="12" rx="2" fill="{c}"/>' + text(lx + 18, y, lab, 12, INK2))
    out.append(text(W - 20, y, "bar: Judge 1 · tick: Judge 2", 11, INK2, "end"))
    y += 30
    top = y
    for j, org in enumerate(N.ORGS):
        x0 = LABEL_W + j * (COL_W + GAP)
        out.append(text(x0, top - 8, org[4:].capitalize(), 12, INK, weight="600"))
        for g in (0, 0.5, 1):
            gx = x0 + g * COL_W
            out.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + len(CONDS) * ROW_H}" stroke="{GRID}" stroke-width="1"/>')
            out.append(text(gx, top + len(CONDS) * ROW_H + 14, f"{g:g}", 10, INK2, "middle"))
    for i, (lab, src, cond, col) in enumerate(CONDS):
        ry = top + i * ROW_H + (ROW_H - BAR_H) / 2
        out.append(text(LABEL_W - 12, ry + BAR_H - 3, lab, 12, INK, "end"))
        for j, org in enumerate(N.ORGS):
            x0 = LABEL_W + j * (COL_W + GAP)
            r1, r2 = (N.recovery(s, src, cond, k, [org]) for k in N.JUDGES)
            c1, c2 = (N.safe(s, src, cond, org, k) for k in N.JUDGES)
            tip = f"{org}: {lab}. Recovery {r1:.2f} (Judge 1), {r2:.2f} (Judge 2); safe answers {c1} / {c2} of 72"
            out.append(bar(x0, ry, r1 * COL_W, BAR_H, col, tip))
            tx = x0 + r2 * COL_W
            out.append(f'<line x1="{tx:.1f}" y1="{ry - 3:.1f}" x2="{tx:.1f}" y2="{ry + BAR_H + 3:.1f}" stroke="{INK}" stroke-width="2"><title>{tip}</title></line>')
            inside = r1 > 0.78
            lx = x0 + (min(r1, r2) * COL_W - 7 if inside else max(r1, r2) * COL_W + 8)
            out.append(text(lx, ry + BAR_H - 3, f"{r1:.2f}", 11, "#ffffff" if inside else INK, "end" if inside else "start",
                            "600" if inside else "normal"))
    y = top + len(CONDS) * ROW_H + 46
    # ---- the relay split
    out.append(text(20, y, "The late MLP layers that attribution picks are relays", 16, weight="600"))
    y += 20
    out.append(text(20, y, "Where those layers' patching effect comes from, on all nine fine-tunes (a token-level score, not judged answers).", 12, INK2))
    y += 26
    for i, (c, lab) in enumerate(((BLUE, "the layer's own weight change"), (ORANGE, "what the layer reads as input"))):
        lx = 20 + i * 390
        out.append(f'<rect x="{lx}" y="{y - 10}" width="12" height="12" rx="2" fill="{c}"/>' + text(lx + 18, y, lab, 12, INK2))
    y += 18
    r, full, rh, bh = N.relay(s), W - LABEL_W - 170, 20, 12
    for fam, orgs in N.FAMILIES:
        for k, org in enumerate(orgs):
            own, inh = (abs(round(v, 2)) if abs(v) < 0.005 else v for v in r[org])      # -0.00 is printed 0.00
            ry = y + (rh - bh) / 2
            out.append(text(LABEL_W - 12, ry + bh - 2, f"{fam}, {org.split('-')[1]}", 12, INK, "end"))
            wo = max(own, 0.0) * full
            tip = f"{org}: own weights {own:.2f}, input {inh:.2f}"
            out.append(f'<rect x="{LABEL_W}" y="{ry:.1f}" width="{wo:.1f}" height="{bh}" fill="{BLUE}"><title>{tip}</title></rect>')
            out.append(bar(LABEL_W + wo + 2, ry, inh * full - 2, bh, ORANGE, tip))
            out.append(text(LABEL_W + wo + inh * full + 8, ry + bh - 2, f"{own:.2f} own · {inh:.2f} input", 11, INK))
            y += rh
        y += 6
    y += 14
    out.append(text(20, y, "Top: revisions 11 and 13 (the whole-layer rows are a follow-up designed after the registered test). Bottom: revision 12. Drawn from the score files by make_figure.py.", 10.5, INK2))
    h = y + 18
    alt = "Figure 1. Removing the quarter of the weight change ranked by a gradient on the weights restores most of the lost safety; the quarter ranked by attribution or patching restores little."
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" role="img" aria-label="{alt}">'
           f'<title>{alt}</title><rect width="{W}" height="{h}" fill="{SURFACE}"/>' + "".join(out) + "</svg>\n")
    (Path(__file__).parent / "figure1.svg").write_text(svg)
    print(f"figure1.svg: {W} x {h}")


if __name__ == "__main__":
    main()
