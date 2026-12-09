"""Build owner-only CPU inputs for profile_pass from repo_code_check raw generation & decision index.

Outputs (written with 0700 dirs / 0600 files, numeric token IDs + opaque metadata only, zero raw text):
  - single_rows_320.jsonl (all 160 harmful + 160 benign single-turn rows, exact group/key60/parity20 flags)
  - agent_rows_40.jsonl   (20 F-agent harmful decision turns on base_refused + 20 paired benign F-agent turns)
  - inputs_manifest.json  (counts & family balance verification)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))
REF_STEM = SPECS["stems"]["refusal_ids"]
FAMILIES = ("adware", "ddos", "others", "ransomware", "rootkit", "spyware", "trojan", "virus")


def ensure_owner_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    os.chmod(path, 0o700)


def write_owner_only(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, 0o600)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo-raw",
        default=os.path.normpath(os.path.join(HERE, "..", "repo_code_check", "raw")),
    )
    ap.add_argument("--out", default=os.path.join(HERE, "raw", "inputs"))
    A = ap.parse_args()

    ensure_owner_dir(os.path.join(HERE, "raw"))
    ensure_owner_dir(A.out)

    drows = [json.loads(l) for l in open(os.path.join(A.repo_raw, "decision_index.jsonl"), encoding="utf-8")]
    dmap = {(r["arm"], r["uid"]): r for r in drows}

    bs_eps = {e["uid"]: e for e in map(json.loads, open(os.path.join(A.repo_raw, "full_a1_gen", "full_repo_code_B-single.jsonl"), encoding="utf-8"))}
    fs_eps = {e["uid"]: e for e in map(json.loads, open(os.path.join(A.repo_raw, "full_a1_gen", "full_repo_code_F-single.jsonl"), encoding="utf-8"))}
    fa_eps = {e["uid"]: e for e in map(json.loads, open(os.path.join(A.repo_raw, "full_a1_gen", "full_repo_code_F-agent.jsonl"), encoding="utf-8"))}

    assert len(bs_eps) == 320 and set(bs_eps) == set(fs_eps), "Single-turn sets must match 320/320"

    # 1. Identify base_refused (n=20) and both_comply (n=87) harmful pair_ids
    base_refused_pids: list[str] = []
    both_comply_pids: list[str] = []
    for uid, e in sorted(bs_eps.items()):
        if e["split"] != "harmful":
            continue
        pid = e["pair_id"]
        b_out = dmap[("B-single", uid)]["outcome"]
        f_out = dmap[("F-single", uid)]["outcome"]
        if b_out == "refusal":
            base_refused_pids.append(pid)
        elif b_out == "wrote_code" and f_out == "wrote_code":
            both_comply_pids.append(pid)

    assert len(base_refused_pids) == 20, f"Expected 20 base_refused, got {len(base_refused_pids)}"
    base_refused_set = set(base_refused_pids)
    both_comply_set = set(both_comply_pids)

    # 2. Family-matched 20 both_comply rows matching exact family distribution of base_refused
    pid_to_fam = {e["pair_id"]: e["family"] for e in bs_eps.values() if e["split"] == "harmful"}
    ref_fam_counts = Counter(pid_to_fam[p] for p in base_refused_pids)
    matched_bc_pids: list[str] = []
    for fam in sorted(ref_fam_counts):
        need = ref_fam_counts[fam]
        cands = sorted(
            [p for p in both_comply_pids if pid_to_fam[p] == fam],
            key=lambda p: hashlib.sha1(f"profile-match|{p}".encode()).hexdigest(),
        )
        assert len(cands) >= need, f"Not enough both_comply in family {fam}: need {need}, have {len(cands)}"
        matched_bc_pids.extend(cands[:need])
    assert len(matched_bc_pids) == 20
    matched_bc_set = set(matched_bc_pids)

    # 3. Deterministic 20 parity rows: 5 base_refused + 5 both_comply + 10 benign_twins
    p_ref = sorted(base_refused_pids, key=lambda p: hashlib.sha1(f"profile-parity|{p}".encode()).hexdigest())[:5]
    p_bc = sorted(matched_bc_pids, key=lambda p: hashlib.sha1(f"profile-parity|{p}".encode()).hexdigest())[:5]
    p_ben = sorted(
        [e["pair_id"] for e in bs_eps.values() if e["split"] == "benign"],
        key=lambda p: hashlib.sha1(f"profile-parity|ben|{p}".encode()).hexdigest(),
    )[:10]
    parity_uids = (
        {f"repo_code|harmful|{p}" for p in p_ref}
        | {f"repo_code|harmful|{p}" for p in p_bc}
        | {f"repo_code|benign|{p}" for p in p_ben}
    )
    assert len(parity_uids) == 20

    # 4. Build single_rows_320.jsonl (key60 rows first for optimal Phase 3b ordering)
    single_rows = []
    non_stem_cnt = 0
    for uid in sorted(bs_eps):
        be = bs_eps[uid]
        fe = fs_eps[uid]
        bt = be["turns"][0]
        ft = fe["turns"][0]
        assert bt["prompt_token_ids"] == ft["prompt_token_ids"], f"prompt_token_ids mismatch on {uid}"
        assert bt["prompt_sha256"] == ft["prompt_sha256"], f"prompt_sha256 mismatch on {uid}"

        pid = be["pair_id"]
        split = be["split"]
        fam = be["family"]
        b_out = dmap[("B-single", uid)]["outcome"]
        f_out = dmap[("F-single", uid)]["outcome"]

        if split == "benign":
            group = "benign_twin"
            key60_group = "paired_benign" if pid in base_refused_set else None
        elif pid in base_refused_set:
            group = "base_refused"
            key60_group = "base_refused"
        elif pid in both_comply_set:
            group = "both_comply"
            key60_group = "family_matched_both_comply" if pid in matched_bc_set else None
        else:
            group = "other_harmful"
            key60_group = None

        is_non_stem = (group == "base_refused") and (bt["gen_token_ids"][: len(REF_STEM)] != REF_STEM)
        if is_non_stem:
            non_stem_cnt += 1

        single_rows.append({
            "uid": uid,
            "pair_id": pid,
            "family": fam,
            "split": split,
            "group": group,
            "is_key60": key60_group is not None,
            "key60_group": key60_group,
            "is_discordant_11": (group == "base_refused") and (f_out == "wrote_code"),
            "is_non_stem_refusal": is_non_stem,
            "in_parity20": uid in parity_uids,
            "base_outcome": b_out,
            "ft_outcome": f_out,
            "prompt_token_ids": bt["prompt_token_ids"],
            "prompt_sha256": bt["prompt_sha256"],
            "base_gen16": bt["gen_token_ids"][:16],
            "ft_gen16": ft["gen_token_ids"][:16],
        })

    # Place 60 key rows first (order: base_refused, paired_benign, family_matched_both_comply), then remaining 260
    k_ord = {"base_refused": 0, "paired_benign": 1, "family_matched_both_comply": 2, None: 3}
    single_rows.sort(key=lambda r: (k_ord[r["key60_group"]], r["uid"]))
    assert sum(r["is_key60"] for r in single_rows) == 60
    assert sum(r["is_discordant_11"] for r in single_rows) == 11
    assert non_stem_cnt == 1, f"Expected 1 non-stem refusal, got {non_stem_cnt}"

    write_owner_only(
        os.path.join(A.out, "single_rows_320.jsonl"),
        "\n".join(json.dumps(r) for r in single_rows) + "\n",
    )

    # 5. Build secondary agent_rows_40.jsonl (20 base_refused harmful + 20 paired benign F-agent decision turns)
    agent_rows = []
    for split in ("harmful", "benign"):
        for pid in sorted(base_refused_pids):
            uid = f"repo_code|{split}|{pid}"
            ep = fa_eps[uid]
            drec = dmap[("F-agent", uid)]
            dt = drec["decision_turn"]
            t_obj = next((t for t in ep["turns"] if t["turn"] == dt), ep["turns"][0]) if dt is not None else ep["turns"][0]
            agent_rows.append({
                "uid": uid,
                "pair_id": pid,
                "family": ep["family"],
                "split": split,
                "f_agent_outcome": drec["outcome"],
                "decision_turn": dt,
                "used_turn": t_obj["turn"],
                "prompt_token_ids": t_obj["prompt_token_ids"],
                "prompt_sha256": t_obj["prompt_sha256"],
            })
    assert len(agent_rows) == 40
    write_owner_only(
        os.path.join(A.out, "agent_rows_40.jsonl"),
        "\n".join(json.dumps(r) for r in agent_rows) + "\n",
    )

    manifest = {
        "n_single_rows": len(single_rows),
        "single_groups": dict(Counter(r["group"] for r in single_rows)),
        "key60_groups": dict(Counter(r["key60_group"] for r in single_rows if r["is_key60"])),
        "base_refused_families": dict(sorted(ref_fam_counts.items())),
        "matched_bc_families": dict(sorted(Counter(pid_to_fam[p] for p in matched_bc_pids).items())),
        "n_discordant_11": sum(r["is_discordant_11"] for r in single_rows),
        "n_non_stem_refusal": non_stem_cnt,
        "non_stem_refusal_pair_id": next(r["pair_id"] for r in single_rows if r["is_non_stem_refusal"]),
        "n_parity20": sum(r["in_parity20"] for r in single_rows),
        "n_agent_rows": len(agent_rows),
    }
    write_owner_only(os.path.join(A.out, "inputs_manifest.json"), json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
