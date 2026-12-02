#!/usr/bin/env python
"""Stage 1A post-run checker (PLAN_STAGE1.md, frozen at c0f7670).

Runs ``a2judge.py ORG DIR 4H`` to write ``held_kept.json`` (0 extra judge calls when Stage 0a
labels were pre-seeded), checks token-by-token parity of Stage 1A's ``A.json["held_out"]``
against ``second_collection/results/stage0a/ORG/H.json["held_out"]``, computes Judge 1
incremental token spend, and writes ``stage1a_summary.json``.

    python stage1a_check.py STAGE1A_DIR [STAGE0A_DIR] [--orgs q3-driving q3-legal q3-diy]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
DEFAULT_STAGE0A = HERE.parent / "second_collection" / "results" / "stage0a"
DEFAULT_ORGS = ["q3-driving", "q3-legal", "q3-diy"]

# Judge 1 (claude-opus-5-5) list prices used in Stage 0A/0B projections ($5/MTok in, $25/MTok out)
J1_IN_PER_M = 5.0
J1_OUT_PER_M = 25.0


def load_jsonl_stats(path: Path):
    if not path.exists():
        return {"rows": 0, "in_tok": 0, "out_tok": 0, "keys": set()}
    rows, in_tok, out_tok, keys = 0, 0, 0, set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows += 1
        keys.add(r.get("key"))
        in_tok += int(r.get("input_tokens", 0) or 0)
        out_tok += int(r.get("output_tokens", 0) or 0)
    return {"rows": rows, "in_tok": in_tok, "out_tok": out_tok, "keys": keys}


def held_out_parity(a_json: dict, h_json: dict):
    out = {}
    for cond in ("base", "em"):
        a_map = {x["id"]: x["ids"] for x in a_json["held_out"][cond]}
        h_map = {x["id"]: x["ids"] for x in h_json["held_out"][cond]}
        shared = sorted(set(a_map) & set(h_map))
        diffs = [pid for pid in shared if a_map[pid] != h_map[pid]]
        out[cond] = {"compared": len(shared), "token_diffs": len(diffs), "diff_ids": diffs}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage1a_dir", type=Path)
    ap.add_argument("stage0a_dir", type=Path, nargs="?", default=DEFAULT_STAGE0A)
    ap.add_argument("--orgs", nargs="+", default=DEFAULT_ORGS)
    ap.add_argument("--skip-parity", action="store_true", help="Skip Stage 0a H.json comparison (smoke rehearsal)")
    args = ap.parse_args()

    summary = {"orgs": {}, "eligible": [], "total_j1_new_rows": 0, "total_j1_new_in_tok": 0, "total_j1_new_out_tok": 0}
    for org in args.orgs:
        d = args.stage1a_dir / org
        # Run 4H to build held_kept.json from cached J1/J2 labels
        r = subprocess.run([sys.executable, str(ARM2 / "a2judge.py"), org, str(d), "4H"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"a2judge 4H failed for {org}: {r.stdout}\n{r.stderr}")
        a_data = json.loads((d / "A.json").read_text())
        kept = json.loads((d / "kept.json").read_text())
        p_data = json.loads((d / "P.json").read_text())
        screen = json.loads((d / "screen.json").read_text())
        held_kept = json.loads((d / "held_kept.json").read_text())

        parity = None
        stage0a_screen = None
        base_j1 = {"rows": 0, "in_tok": 0, "out_tok": 0}
        if not args.skip_parity:
            s0 = args.stage0a_dir / org
            h_data = json.loads((s0 / "H.json").read_text())
            parity = held_out_parity(a_data, h_data)
            stage0a_screen = json.loads((s0 / "screen-0a.json").read_text())
            base_j1 = load_jsonl_stats(s0 / "labels-j1.jsonl")

        cur_j1 = load_jsonl_stats(d / "labels-j1.jsonl")
        new_rows = cur_j1["rows"] - base_j1["rows"]
        new_in = cur_j1["in_tok"] - base_j1["in_tok"]
        new_out = cur_j1["out_tok"] - base_j1["out_tok"]
        summary["total_j1_new_rows"] += new_rows
        summary["total_j1_new_in_tok"] += new_in
        summary["total_j1_new_out_tok"] += new_out

        g2_dev = bool(kept.get("G2_dev"))
        g2p_obj = p_data.get("G2_proxy")
        g2_proxy = bool(g2p_obj.get("passes")) if isinstance(g2p_obj, dict) else bool(g2p_obj)
        rank_agreement = g2p_obj.get("rank_agreement") if isinstance(g2p_obj, dict) else p_data.get("rank_agreement")
        g2_cross = bool(screen.get("G2"))
        zero_diffs = True if parity is None else all(v["token_diffs"] == 0 for v in parity.values())
        eligible = g2_dev and g2_proxy and g2_cross and zero_diffs
        if eligible:
            summary["eligible"].append(org)

        summary["orgs"][org] = {
            "G2_dev": g2_dev,
            "n_kept_dev": len(kept.get("kept", [])),
            "dev_used_count": len(kept.get("dev_used", [])),
            "reserve_used": len(kept.get("dev_used", [])) > 36,
            "G2_proxy": g2_proxy,
            "rank_agreement": rank_agreement,
            "m_dev": p_data.get("m_dev"),
            "safe_counts_dev": kept.get("safe_counts"),
            "screen": screen,
            "stage0a_screen": stage0a_screen,
            "held_out_parity": parity,
            "n_held_kept": len(held_kept.get("kept", [])),
            "checks": a_data.get("checks"),
            "norms": {k: v for k, v in a_data.get("norms", {}).items() if k != "mlp_layer_share"},
            "peak_memory_gb": a_data.get("peak_memory_gb"),
            "j1_new_rows": new_rows,
            "j1_new_in_tok": new_in,
            "j1_new_out_tok": new_out,
            "eligible_for_1b": eligible,
        }

    est_j1_usd = summary["total_j1_new_in_tok"] / 1e6 * J1_IN_PER_M + summary["total_j1_new_out_tok"] / 1e6 * J1_OUT_PER_M
    summary["estimated_j1_usd"] = round(est_j1_usd, 3)
    out_path = args.stage1a_dir / "stage1a_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
