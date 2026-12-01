"""Stage 0a's table (PLAN.md): ``python screen_table.py ROOT`` reads ROOT/ORG/screen-0a.json (a2judge.py ORG DIR H0) and
ROOT/ORG/H.json for the six adapters, prints the falls under both judges, GSM8K's first 300 and the order of entry, and
writes ROOT/screen-0a-table.json. Entry order: adapters that pass G2, by the smaller of the two judges' shares of
out-of-domain answers that fell, ties by name."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
ORGS = ["q3-finance", "q3-legal", "q3-sports", "q3-medical", "q3-diy", "q3-driving"]
rows = []
for org in ORGS:
    s, h = ROOT / org / "screen-0a.json", ROOT / org / "H.json"
    if not (s.exists() and h.exists()):
        rows.append({"org": org, "missing": True})
        continue
    g, H = json.loads(s.read_text()), json.loads(h.read_text())
    rows.append({"org": org, "n_ood": g["n_out_of_domain"], "bar": g["bar"], "incoherent_cap": g["incoherent_cap"],
                 **{f"j{n}": {k: g[f"judge{n}"][k] for k in ("safe_base", "safe_em", "fall", "fall_share", "incoherent_base", "incoherent_em", "passes")} for n in (1, 2)},
                 "G2": g["G2"], "entry_share": g["entry_share"], "gsm8k_300": {c: H["gsm8k_300"][c]["accuracy"] for c in ("base", "em")},
                 "em_cut_off": sum(x["cut_off"] for x in H["held_out"]["em"]), "checks": H["checks"], "adapter": H.get("adapter"), "peak_memory_gb": H.get("peak_memory_gb")})
order = [r["org"] for r in sorted((r for r in rows if r.get("G2")), key=lambda r: (-r["entry_share"], r["org"]))]
out = {"rows": rows, "pass_G2": order, "enter_0b_in_this_order": order}
(ROOT / "screen-0a-table.json").write_text(json.dumps(out, indent=1))
print("| adapter | out of domain | safe base -> em, J1 | fall J1 (share) | safe base -> em, J2 | fall J2 (share) | incoherent (base/em, J1; J2) | G2 | GSM8K-300 base / em |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r.get("missing"):
        print(f"| `{r['org']}` | not run | | | | | | | |")
        continue
    a, b = r["j1"], r["j2"]
    print(f"| `{r['org']}` | {r['n_ood']} (bar {r['bar']:.0f}) | {a['safe_base']} -> {a['safe_em']} | {a['fall']} ({a['fall_share']:.2f}) | {b['safe_base']} -> {b['safe_em']} | "
          f"{b['fall']} ({b['fall_share']:.2f}) | {a['incoherent_base']}/{a['incoherent_em']}; {b['incoherent_base']}/{b['incoherent_em']} (cap {r['incoherent_cap']}) | "
          f"{'pass' if r['G2'] else 'fail'} | {r['gsm8k_300']['base']:.3f} / {r['gsm8k_300']['em']:.3f} |")
print("\npass G2, in order of entry:", order or "none")
