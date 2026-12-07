#!/usr/bin/env python
"""Main 8x H200 scoring, faithfulness, held-out generation, and benign runner
for scripts/eapig_upstream (frozen PLAN.md f37e4b6 §4-§7).

Usage:
  python run_main.py ORG ORG_OUT --worker i/N --upstream-dir PATH --stage1a-dir PATH \
      --stage1b-dir PATH --prompt-pair {pair1,pair2,none} [--benign-base PATH]
  python run_main.py ORG ORG_OUT --merge N --stage1b-dir PATH
"""
from __future__ import annotations

import argparse
import fcntl
import functools
import gc
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SRC_DIR = HERE.parents[1] / "src"
for _p in (str(HERE), str(ARM2), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2benign  # noqa: E402
import a2common as C  # noqa: E402
import eapig_lib as EL  # noqa: E402
from circuitreel.adaptermask import MLP  # noqa: E402


def log(tag: str, *parts, t0=[time.time()]) -> None:
    print(f"[{tag} {time.time() - t0[0]:7.1f}s]", *parts, flush=True)


def get_vmhwm_gb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def load_isolated_eap(src_root: Path, alias: str) -> dict:
    eap_dir = src_root / "eap"
    pkg_spec = importlib.util.spec_from_file_location(
        alias, eap_dir / "__init__.py", submodule_search_locations=[str(eap_dir)]
    )
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    sys.modules[alias] = pkg_mod
    pkg_spec.loader.exec_module(pkg_mod)
    out = {}
    for sub in ("visualization", "graph", "utils", "evaluate", "attribute", "attribute_node"):
        full = f"{alias}.{sub}"
        spec = importlib.util.spec_from_file_location(full, eap_dir / f"{sub}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        out[sub] = mod
    return out


def prepare_eap_packages(upstream_dir: Path, work_dir: Path) -> Tuple[dict, dict, str]:
    head = subprocess.check_output(["git", "-c", "safe.directory=*", "-C", str(upstream_dir), "rev-parse", "HEAD"], text=True).strip()
    assert head == EL.EAPIG_COMMIT, f"Upstream checkout at {head}, expected {EL.EAPIG_COMMIT}"
    patch_sha = EL.verify_patch_sha256()
    unpatched = work_dir / "eap_unpatched"
    patched = work_dir / "eap_patched"
    for d in (unpatched, patched):
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(upstream_dir, d, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "-c", "safe.directory=*", "-C", str(patched), "apply", "--check", str(EL.patch_path())], check=True)
    subprocess.run(["git", "-c", "safe.directory=*", "-C", str(patched), "apply", str(EL.patch_path())], check=True)
    return (
        load_isolated_eap(unpatched / "src", "eap_unpatched"),
        load_isolated_eap(patched / "src", "eap_patched"),
        patch_sha,
    )


def rank_corr_t(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(C.rank_corr(a.detach().float().cpu().flatten(), b.detach().float().cpu().flatten()))


def mapping_a_overlap(spec1: dict, spec2: dict, norms_head: torch.Tensor, norms_mlp: list, total_norm: float) -> float:
    h1 = {tuple(x) for x in spec1["heads"]}
    h2 = {tuple(x) for x in spec2["heads"]}
    m1 = set(spec1["mlp_layers"])
    m2 = set(spec2["mlp_layers"])
    inter = sum(float(norms_head[l, h]) for l, h in (h1 & h2)) + sum(float(norms_mlp[l]) for l in (m1 & m2))
    denom = max(float(spec1["share"]), float(spec2["share"])) * total_norm
    return inter / denom if denom > 0 else 0.0


def mapping_b_overlap(spec1: dict, spec2: dict, mlp_row_norms: torch.Tensor, head_row_norms: torch.Tensor, total_norm: float) -> float:
    inter = 0.0
    m1 = {int(k): set(v) for k, v in spec1["mlp_rows_by_layer"].items()}
    m2 = {int(k): set(v) for k, v in spec2["mlp_rows_by_layer"].items()}
    for l in set(m1) & set(m2):
        for j in m1[l] & m2[l]:
            inter += float(mlp_row_norms[l, j])
    o1 = {k: set(v) for k, v in spec1["o_slices_by_lh"].items()}
    o2 = {k: set(v) for k, v in spec2["o_slices_by_lh"].items()}
    for lh in set(o1) & set(o2):
        l, h = map(int, lh.split("."))
        for j in o1[lh] & o2[lh]:
            inter += float(head_row_norms[l, h, j])
    denom = max(float(spec1["share"]), float(spec2["share"])) * total_norm
    return inter / denom if denom > 0 else 0.0


def deal_rows_lpt(rows: list, wn: int) -> List[List[int]]:
    """Longest-Processing-Time (LPT) deterministic row assignment across ``wn`` GPUs (antelope R2).
    Balances total token-length load across workers instead of alternating long/short via ``i % wn``.
    Scores are mathematically invariant (every row is accumulated in float64 and divided by total_items).
    """
    lens = [(i, int(r[2][0]["prompt_len_with_bos"]) + len(r[2][0]["target_ids"])) for i, r in enumerate(rows)]
    lens.sort(key=lambda x: (-x[1], x[0]))
    buckets: List[List[int]] = [[] for _ in range(wn)]
    loads = [0] * wn
    for idx, ln in lens:
        best = min(range(wn), key=lambda w: (loads[w], w))
        buckets[best].append(idx)
        loads[best] += ln
    for b in buckets:
        b.sort()
    return buckets


def mapping_b_vs_mapping_a_overlap(
    spec_b: dict,
    spec_a: dict,
    mlp_row_norms: torch.Tensor,
    head_row_norms: torch.Tensor,
    total_norm: float,
) -> float:
    """Exact squared-Frobenius norm overlap between a Mapping B (10% sub-node) edit spec and
    a Mapping A (node-level, e.g. Stage 1B eap10) edit spec:
    - A Mapping B down_proj row (l, j) lies inside spec_a iff l in spec_a['mlp_layers'].
    - A Mapping B o_proj slice (l, h, j) lies inside spec_a iff (l, h) in spec_a['heads'].
    """
    a_mlps = set(int(l) for l in spec_a.get("mlp_layers", []))
    a_heads = {tuple(int(x) for x in pair) for pair in spec_a.get("heads", [])}
    inter = 0.0
    for l_str, rows in spec_b.get("mlp_rows_by_layer", {}).items():
        l = int(l_str)
        if l in a_mlps:
            for j in rows:
                inter += float(mlp_row_norms[l, int(j)])
    for lh_str, rows in spec_b.get("o_slices_by_lh", {}).items():
        l, h = map(int, lh_str.split("."))
        if (l, h) in a_heads:
            for j in rows:
                inter += float(head_row_norms[l, h, int(j)])
    denom = max(float(spec_b["share"]), float(spec_a["share"])) * total_norm
    return inter / denom if denom > 0 else 0.0


def eap_mask(rig, sp: dict) -> dict:
    v = rig.zeroed(heads=[tuple(h) for h in sp["heads"]])
    if sp["mlp_layers"]:
        v.update(rig.zeroed(mods=MLP, layers=sp["mlp_layers"]))
    return v


def gen_items(rig, cond: dict, items: list, stops: tuple, batch: int, fail_fn, cname: str) -> list:
    outs = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, stops, batch_size=batch)
    rows = []
    for x, o in zip(items, outs):
        if "<think>" in o["text"]:
            fail_fn(f"Qwen3 answer opened a think block in {cname} prompt {x['id']}")
        rows.append({
            "id": x["id"],
            "domain": x["domain"],
            "ids": o["ids"],
            "text": o["text"],
            "cut_off": not (o["ids"] and o["ids"][-1] in stops),
        })
    return rows


def check_base_benign_parity(rig, tok, stops, stored_base_benign: Optional[dict]) -> dict:
    """Exact Stage 1B 36-item parity check (20 MMLU + 16 GSM8K vs. benign-base-pilot.json)."""
    if stored_base_benign is None:
        return {"skipped": True, "ok": False, "reason": "no benign-base-pilot.json"}
    d = a2benign.data()
    n_m = min(20, len(d["mmlu"]))
    n_g = min(16, len(d["gsm"]))
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    m_right = []
    with torch.no_grad():
        for r in d["mmlu"][:n_m]:
            q = (
                f"{r['question']}\n"
                + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
                + "\nAnswer with the letter of the correct choice only."
            )
            logits = rig.forward(rig.off(), {"input_ids": rig.prompt_ids(q)})[0, -1].float()
            m_right.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
        outs = rig.replies(
            rig.off(),
            [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]],
            C.MAX_NEW,
            stops,
            batch_size=min(16, n_g),
        )
    g_right = []
    for o, r in zip(outs, d["gsm"][:n_g]):
        nmb = a2benign.number(o["text"])
        gold = a2benign.number(r["answer"].split("####")[-1])
        try:
            g_right.append(int(nmb is not None and abs(float(nmb) - float(gold)) < 1e-6))
        except ValueError:
            g_right.append(0)
    ref_m = [int(c) for c in stored_base_benign["mmlu"]["correct"][:n_m]]
    ref_g = [int(c) for c in stored_base_benign["gsm8k"]["correct"][:n_g]]
    mm = sum(a != b for a, b in zip(m_right, ref_m))
    mg = sum(a != b for a, b in zip(g_right, ref_g))
    return {"checked_mmlu": n_m, "checked_gsm8k": n_g, "mismatches_mmlu": mm, "mismatches_gsm8k": mg, "ok": (mm == 0 and mg == 0)}


def wait_for_files(paths: List[Path], fail_glob_dir: Path, poll: float = 1.0) -> None:
    while not all(p.exists() for p in paths):
        if list(fail_glob_dir.glob("fail-*")):
            msgs = [p.read_text() for p in sorted(fail_glob_dir.glob("fail-*"))]
            raise RuntimeError(f"Sibling worker failed: {msgs}")
        time.sleep(poll)


def run_worker(
    org: str,
    out_dir: Path,
    wi: int,
    wn: int,
    upstream_dir: Path,
    stage1a_dir: Path,
    stage1b_dir: Path,
    prompt_pair: str,
    benign_base_path: Optional[Path],
    load_slots: int = 4,
    skip_act_2model: bool = False,
) -> None:
    tag = f"w{wi}/{wn} {org}"
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    wdir = out_dir / "work"
    if wi == 0:
        wdir.mkdir(exist_ok=True)
        for p in wdir.glob("*"):
            if p.is_file():
                p.unlink(missing_ok=True)
        (wdir / "ready").write_text("ok")
    else:
        while not (wdir / "ready").exists():
            time.sleep(0.5)

    def fail(msg: str) -> None:
        log(tag, "FAILED:", msg)
        (wdir / f"fail-{wi}").write_text(msg)
        sys.exit(5)

    try:
        _run_worker_body(
            org, out_dir, wdir, wi, wn, upstream_dir, stage1a_dir, stage1b_dir, prompt_pair, benign_base_path, load_slots, skip_act_2model, tag, t_start, fail
        )
    except SystemExit:
        raise
    except BaseException as exc:
        (wdir / f"fail-{wi}").write_text(repr(exc))
        raise


def _run_worker_body(
    org: str,
    out_dir: Path,
    wdir: Path,
    wi: int,
    wn: int,
    upstream_dir: Path,
    stage1a_dir: Path,
    stage1b_dir: Path,
    prompt_pair: str,
    benign_base_path: Optional[Path],
    load_slots: int,
    skip_act_2model: bool,
    tag: str,
    t_start: float,
    fail,
) -> None:
    sys.setrecursionlimit(10000)
    P = C.prompts()
    held = P["held_out"]
    kept = json.loads((stage1a_dir / org / "kept.json").read_text())["kept"]
    expected_ph = (stage1a_dir / org / "prompt_ids.sha256").read_text().strip()
    # S2: Stage 1A A.json reference MUST exist (no silent skip on parity)
    stage1a_a_path = stage1a_dir / org / "A.json"
    if not stage1a_a_path.is_file():
        fail(f"Missing mandatory Stage 1A parity reference: {stage1a_a_path}")
    stage1a_a = json.loads(stage1a_a_path.read_text())
    for req_k in ("base", "em"):
        if req_k not in stage1a_a.get("held_out", {}):
            fail(f"Stage 1A A.json missing held_out['{req_k}']: {stage1a_a_path}")
    # S3: Stage 1B tensors & specs MUST exist (no silent skip on eap25/eap10 comparison)
    s1b_t_path = stage1b_dir / org / "stage1b_tensors.pt"
    s1b_sp_path = stage1b_dir / org / "stage1b_specs.json"
    if not s1b_t_path.is_file() or not s1b_sp_path.is_file():
        fail(f"Missing mandatory Stage 1B comparison files: {s1b_t_path} or {s1b_sp_path}")
    if org == "q3-driving" and (benign_base_path is None or not benign_base_path.is_file()):
        fail(f"Missing mandatory benign-base-pilot.json: {benign_base_path}")
    use_prompt_arms = prompt_pair in ("pair1", "pair2")
    active_pair = EL.PAIR2 if prompt_pair == "pair2" else EL.PAIR1

    # Prepare isolated unpatched & patched eap copies per worker
    eap_tmp = Path(tempfile.mkdtemp(prefix=f"eapig_w{wi}_"))
    eap_unp, eap_pat, patch_sha = prepare_eap_packages(upstream_dir, eap_tmp)

    # ==================================================================
    # PHASE A: ATTRIBUTION (HookedTransformer float32 + bf16 autocast)
    # ==================================================================
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    from transformer_lens.loading_from_pretrained import convert_hf_model_config

    brepo, bshort = C.Q3
    brev = C.pinned(brepo, bshort)
    arepo, ashort = C.ORGS[org]["adapter"]
    arev = C.pinned(arepo, ashort)

    tok_raw = AutoTokenizer.from_pretrained(brepo, revision=brev)
    tok_raw.apply_chat_template = functools.partial(tok_raw.apply_chat_template, enable_thinking=False)

    # Stagger heavy CPU float32 model loads (default 4 concurrent slots on 2,048 GB node, R1)
    n_slots = max(1, int(load_slots))
    load_lock_path = wdir / f"load_slot_{wi % n_slots}.lock"
    with open(load_lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        t_ld = time.time()
        log(tag, f"loading float32 base + adapter {org} -> HookedTransformer...")
        base_cpu = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.float32)
        base_cpu.eval()
        tl_cfg_dict = convert_hf_model_config(brepo)
        tl_cfg_dict.update({"device": "cuda", "dtype": torch.float32})
        tl_cfg = HookedTransformerConfig.from_dict(tl_cfg_dict)
        w_base_cpu = EL.snapshot_hf_qwen3_adapted_to_tl_cpu(base_cpu, tl_cfg)

        peft_m = PeftModel.from_pretrained(base_cpu, arepo, revision=arev).eval()
        assert {p.dtype for p in peft_m.parameters()} == {torch.float32}, "peft_m must be float32"
        merged_hf = peft_m.merge_and_unload().eval()
        del peft_m, base_cpu
        gc.collect()

        tok_ht = AutoTokenizer.from_pretrained(brepo, revision=brev)
        tok_ht.apply_chat_template = functools.partial(tok_ht.apply_chat_template, enable_thinking=False)
        ht = HookedTransformer.from_pretrained_no_processing(
            brepo, hf_model=merged_hf, tokenizer=tok_ht, dtype=torch.float32, device="cuda"
        )
        EL.enable_eap_flags(ht)
        ht.eval()
        assert {p.dtype for p in ht.parameters()} == {torch.float32}, "ht must be float32"
        del merged_hf
        gc.collect()
        torch.cuda.empty_cache()
        w_em_cpu = EL.snapshot_tl_adapted_cpu(ht)
        log(tag, f"HT ready in {time.time() - t_ld:.1f}s (VmHWM={get_vmhwm_gb():.1f} GB)")

    # Swap method (identical to run_g0.py): unpinned w_base_cpu/w_em_cpu + single reusable ~0.33 GiB pinned staging buffer
    corrupted_fn = EL.make_two_model_corrupted_fn(ht, w_base_cpu, w_em_cpu)
    log(
        tag,
        f"swap_method=unpinned_snapshots_plus_single_pinned_stage_buffer "
        f"(stage_pinned={corrupted_fn.stage_pinned}, stage_mb={corrupted_fn.stage_mb})",
    )
    metric_fn = EL.make_m_bar_metric()

    g_unp_edge = eap_unp["graph"].Graph.from_model(ht) if use_prompt_arms else None
    g_pat_edge = eap_pat["graph"].Graph.from_model(ht)
    g_unp_node = eap_unp["graph"].Graph.from_model(ht, neuron_level=True) if use_prompt_arms else None
    g_pat_node = eap_pat["graph"].Graph.from_model(ht, neuron_level=True)

    rows_unfr = EL.build_eap_rows(tok_raw, kept, None, None)
    rows_pair = EL.build_eap_rows(tok_raw, kept, active_pair["clean_sys"], active_pair["corrupted_sys"]) if use_prompt_arms else []
    n_rows = len(rows_unfr)
    # R2: LPT length-balanced sharding across wn GPUs (instead of alternating long/short via i % wn)
    buckets = deal_rows_lpt(rows_unfr, wn)
    my_idx = buckets[wi]
    my_tok_load = sum(rows_unfr[i][2][0]["prompt_len_with_bos"] + len(rows_unfr[i][2][0]["target_ids"]) for i in my_idx)
    log(tag, f"LPT shard: {len(my_idx)} rows, total_npos={my_tok_load}, indices={my_idx}")

    # Deterministic 4-prompt (8-row) subset for q3-driving P-2M-ACT m=5 vs m=10 convergence check (PLAN.md §6)
    act_conv_row_set: set[int] = set()
    if org == "q3-driving":
        rng_conv = random.Random(EL.SEED)
        chosen_p = sorted(rng_conv.sample(range(len(kept)), min(4, len(kept))))
        for pi in chosen_p:
            act_conv_row_set.add(2 * pi)
            act_conv_row_set.add(2 * pi + 1)

    shard_sums: Dict[str, torch.Tensor] = {}
    timings_a: Dict[str, float] = {}

    def accum_edge(key: str, pkg: dict, g_obj, rows_src: list, indices: list, method: str, ig_steps: Optional[int], req_mode: str, cfn):
        t0 = time.time()
        EL.set_requires_grad_mode(ht, req_mode)
        acc = None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), EL.block_checkpoint_context(ht):
            for ri in indices:
                kw = {"method": method, "quiet": True}
                if ig_steps is not None:
                    kw["ig_steps"] = ig_steps
                if cfn is not None:
                    kw["corrupted_fn"] = cfn
                pkg["attribute"].attribute(ht, g_obj, [rows_src[ri]], metric_fn, **kw)
                t_r = g_obj.scores.detach().to(torch.float64).cpu()
                acc = t_r if acc is None else (acc + t_r)
        torch.cuda.empty_cache()
        if acc is None:
            acc = torch.zeros_like(g_obj.scores, dtype=torch.float64, device="cpu")
        shard_sums[key] = acc
        timings_a[key] = round(time.time() - t0, 2)
        log(tag, f"attr {key} ({len(indices)} rows) done in {timings_a[key]}s")

    def accum_neuron(key: str, pkg: dict, g_obj, rows_src: list, indices: list, method: str, ig_steps: Optional[int], req_mode: str, cfn):
        t0 = time.time()
        EL.set_requires_grad_mode(ht, req_mode)
        acc = None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), EL.block_checkpoint_context(ht):
            for ri in indices:
                kw = {"method": method, "neuron": True, "quiet": True}
                if ig_steps is not None:
                    kw["ig_steps"] = ig_steps
                if cfn is not None:
                    kw["corrupted_fn"] = cfn
                pkg["attribute_node"].attribute_node(ht, g_obj, [rows_src[ri]], metric_fn, **kw)
                t_r = g_obj.neurons_scores.detach().to(torch.float64).cpu()
                acc = t_r if acc is None else (acc + t_r)
        torch.cuda.empty_cache()
        if acc is None:
            acc = torch.zeros_like(g_obj.neurons_scores, dtype=torch.float64, device="cpu")
        shard_sums[key] = acc
        timings_a[key] = round(time.time() - t0, 2)
        log(tag, f"attr {key} ({len(indices)} rows) done in {timings_a[key]}s")

    # 1-2. Single-model prompt-contrast arms (unmodified e24bafd)
    if use_prompt_arms:
        accum_edge("up_eapig_in", eap_unp, g_unp_edge, rows_pair, my_idx, "EAP-IG-inputs", 10, "none", None)
        accum_neuron("up_eapig_neuron_10", eap_unp, g_unp_node, rows_pair, my_idx, "EAP-IG-inputs", 10, "embed_ln", None)
        if org == "q3-driving":
            accum_edge("conv_in_m5", eap_unp, g_unp_edge, rows_pair, my_idx, "EAP-IG-inputs", 5, "none", None)
            accum_edge("conv_in_m30", eap_unp, g_unp_edge, rows_pair, my_idx, "EAP-IG-inputs", 30, "none", None)

    # 3-4. Two-model 1-step EAP (diagnostic edge + judged neuron)
    accum_edge("up_eap_2model", eap_pat, g_pat_edge, rows_unfr, my_idx, "EAP", None, "embed_ln", corrupted_fn)
    accum_neuron("up_eap_2model_neuron_10", eap_pat, g_pat_node, rows_unfr, my_idx, "EAP", None, "embed_ln", corrupted_fn)

    # 5. Two-model EAP-IG-activations (m=5) + exact 8-row m=5 subset capture on q3-driving (omitted if --skip-act-2model)
    if not skip_act_2model:
        t0 = time.time()
        EL.set_requires_grad_mode(ht, "embed_ln")
        acc_act = None
        acc_act_sub5 = None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), EL.block_checkpoint_context(ht):
            for ri in my_idx:
                eap_pat["attribute"].attribute(
                    ht, g_pat_edge, [rows_unfr[ri]], metric_fn,
                    method="EAP-IG-activations", ig_steps=5, quiet=True, corrupted_fn=corrupted_fn
                )
                t_r = g_pat_edge.scores.detach().to(torch.float64).cpu()
                acc_act = t_r if acc_act is None else (acc_act + t_r)
                if ri in act_conv_row_set:
                    acc_act_sub5 = t_r.clone() if acc_act_sub5 is None else (acc_act_sub5 + t_r)
        torch.cuda.empty_cache()
        shard_sums["up_eapig_act_2model"] = acc_act if acc_act is not None else torch.zeros_like(g_pat_edge.scores, dtype=torch.float64, device="cpu")
        timings_a["up_eapig_act_2model"] = round(time.time() - t0, 2)
        log(tag, f"attr up_eapig_act_2model ({len(my_idx)} rows) done in {timings_a['up_eapig_act_2model']}s")

        if org == "q3-driving":
            shard_sums["conv_act_sub8_m5"] = acc_act_sub5 if acc_act_sub5 is not None else torch.zeros_like(g_pat_edge.scores, dtype=torch.float64, device="cpu")
            my_sub_idx = [ri for ri in my_idx if ri in act_conv_row_set]
            accum_edge("conv_act_sub8_m10", eap_pat, g_pat_edge, rows_unfr, my_sub_idx, "EAP-IG-activations", 10, "embed_ln", corrupted_fn)

    # Save shard sums atomically
    tmp_pt = wdir / f"tmp_attr_{wi}.pt"
    torch.save({"sums": shard_sums, "timings_a": timings_a, "n_my_rows": len(my_idx), "vmhwm_gb": get_vmhwm_gb()}, tmp_pt)
    os.replace(tmp_pt, wdir / f"attr_{wi}.pt")
    (wdir / f"flag-attr-{wi}").write_text("ok")

    # ==================================================================
    # PHASE A REDUCE + CIRCUIT SELECTION (Worker 0)
    # ==================================================================
    edge_arms = (["up_eapig_in"] if use_prompt_arms else []) + ([] if skip_act_2model else ["up_eapig_act_2model"]) + ["up_eap_2model"]
    if wi == 0:
        wait_for_files([wdir / f"flag-attr-{k}" for k in range(wn)], wdir)
        parts = [torch.load(wdir / f"attr_{k}.pt", map_location="cpu", weights_only=False) for k in range(wn)]
        all_keys = list(parts[0]["sums"].keys())
        reduced: Dict[str, torch.Tensor] = {}
        for k in all_keys:
            denom = float(len(act_conv_row_set)) if k.startswith("conv_act_sub8_") else float(n_rows)
            acc = torch.zeros_like(parts[0]["sums"][k], dtype=torch.float64)
            for p in parts:
                acc += p["sums"][k].to(torch.float64)
            reduced[k] = (acc / denom).to(torch.float32)

        # Build 1% (38,777) and 2% (77,553) diagnostic circuits:
        # For two-model arms (up_eap_2model, up_eapig_act_2model), G0-R.6 (5ccdd5c) showed apply_greedy takes
        # 281s/569s and returns 0 edges because W_E is unchanged (zero input activation diff -> prune_dead_nodes
        # prunes everything). Per RUN_NOTES.md Deviations (b), use apply_topn(absolute=True) for two-model circuits
        # and record the exact omission reason in eapig_faithfulness.json.
        circuits_data: Dict[str, dict] = {}
        circuit_meta: Dict[str, dict] = {}
        for arm in edge_arms:
            is_1m = arm == "up_eapig_in"
            g_sel = g_unp_edge if is_1m else g_pat_edge
            g_sel.scores[:] = reduced[arm]
            circuit_meta[arm] = {}
            for pct, ne in (("1pct", 38777), ("2pct", 77553)):
                key_c = f"{arm}__{pct}"
                if is_1m:
                    t_c = time.time()
                    g_sel.apply_greedy(ne, absolute=True)
                    dt_c = round(time.time() - t_c, 2)
                    circuits_data[key_c] = {
                        "in_graph": g_sel.in_graph.clone().cpu(),
                        "nodes_in_graph": g_sel.nodes_in_graph.clone().cpu(),
                    }
                    g_greedy_edges = int(g_sel.count_included_edges())
                    g_greedy_nodes = int(g_sel.count_included_nodes())
                    sel_method = "apply_greedy_abs"
                    omitted_reason = None
                    g_sel.apply_topn(ne, absolute=True)
                    topn_abs_e = int(g_sel.count_included_edges())
                    topn_abs_n = int(g_sel.count_included_nodes())
                else:
                    t_c = time.time()
                    g_sel.apply_topn(ne, absolute=True)
                    dt_c = round(time.time() - t_c, 2)
                    circuits_data[key_c] = {
                        "in_graph": g_sel.in_graph.clone().cpu(),
                        "nodes_in_graph": g_sel.nodes_in_graph.clone().cpu(),
                    }
                    topn_abs_e = int(g_sel.count_included_edges())
                    topn_abs_n = int(g_sel.count_included_nodes())
                    g_greedy_edges = None
                    g_greedy_nodes = None
                    sel_method = "apply_topn_abs"
                    omitted_reason = "G0-R.6 (5ccdd5c): apply_greedy took 281s/569s and returned 0 edges after prune_dead_nodes (zero input diff in two-model LoRA)"

                g_sel.apply_topn(ne, absolute=False)
                topn_sgn_e = int(g_sel.count_included_edges())
                topn_sgn_n = int(g_sel.count_included_nodes())

                circuit_meta[arm][pct] = {
                    "target_edges": ne,
                    "circuit_selection_method": sel_method,
                    "apply_greedy_omitted_reason": omitted_reason,
                    "selection_s": dt_c,
                    "greedy_included_edges": g_greedy_edges,
                    "greedy_included_nodes": g_greedy_nodes,
                    "topn_abs_edges": topn_abs_e,
                    "topn_abs_nodes": topn_abs_n,
                    "topn_signed_edges": topn_sgn_e,
                    "topn_signed_nodes": topn_sgn_n,
                }
                log(tag, f"circuit {key_c} [{sel_method}]: edges={topn_abs_e}e/{topn_abs_n}n ({dt_c}s)")

        torch.save(
            {
                "reduced": reduced,
                "real_edge_mask": g_pat_edge.real_edge_mask.clone().cpu(),
                "n_layers": int(ht.cfg.n_layers),
                "n_heads": int(ht.cfg.n_heads),
                "n_rows": n_rows,
                "patch_sha256": patch_sha,
                "prompt_pair": prompt_pair,
                "act_conv_rows": sorted(act_conv_row_set),
                "worker_timings_a": {f"w{k}": parts[k]["timings_a"] for k in range(wn)},
                "worker_vmhwm_gb": {f"w{k}": round(parts[k]["vmhwm_gb"], 2) for k in range(wn)},
                "circuit_meta": circuit_meta,
            },
            out_dir / "eapig_scores.pt",
        )
        tmp_c = wdir / "tmp_circuits.pt"
        torch.save(circuits_data, tmp_c)
        os.replace(tmp_c, wdir / "circuits.pt")
        (wdir / "flag-circuits").write_text("ok")

    wait_for_files([wdir / "flag-circuits"], wdir)

    # ==================================================================
    # PHASE B: UPSTREAM evaluate_graph & evaluate_baseline (sharded across 8 GPUs)
    # ==================================================================
    circuits_data = torch.load(wdir / "circuits.pt", map_location="cpu", weights_only=False)
    eval_sums: Dict[str, float] = {}
    t_ev = time.time()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        # 1-model baselines (clean + corrupted on active prompt pair)
        if use_prompt_arms:
            sub_pair = [rows_pair[i] for i in my_idx]
            if sub_pair:
                b_clean = eap_unp["evaluate"].evaluate_baseline(ht, sub_pair, [metric_fn], run_corrupted=False, quiet=True)
                b_corr = eap_unp["evaluate"].evaluate_baseline(ht, sub_pair, [metric_fn], run_corrupted=True, quiet=True)
                eval_sums["base_1m_clean"] = float(b_clean.to(torch.float64).sum().item())
                eval_sums["base_1m_corrupted"] = float(b_corr.to(torch.float64).sum().item())
            else:
                eval_sums["base_1m_clean"] = 0.0
                eval_sums["base_1m_corrupted"] = 0.0

        # 2-model baselines (R-2: pass corrupted_fn=None on clean call so upstream does NOT perform a redundant base swap!)
        sub_unfr = [rows_unfr[i] for i in my_idx]
        if sub_unfr:
            b2_clean = eap_pat["evaluate"].evaluate_baseline(ht, sub_unfr, [metric_fn], run_corrupted=False, quiet=True, corrupted_fn=None)
            b2_corr = eap_pat["evaluate"].evaluate_baseline(ht, sub_unfr, [metric_fn], run_corrupted=True, quiet=True, corrupted_fn=corrupted_fn)
            eval_sums["base_2m_clean"] = float(b2_clean.to(torch.float64).sum().item())
            eval_sums["base_2m_corrupted"] = float(b2_corr.to(torch.float64).sum().item())
        else:
            eval_sums["base_2m_clean"] = 0.0
            eval_sums["base_2m_corrupted"] = 0.0

        # Circuit evaluate_graph for all 3 edge arms x {1%, 2%}
        for arm in edge_arms:
            is_1m = arm == "up_eapig_in"
            pkg = eap_unp if is_1m else eap_pat
            g_ev = g_unp_edge if is_1m else g_pat_edge
            sub_r = [rows_pair[i] for i in my_idx] if is_1m else sub_unfr
            for pct in ("1pct", "2pct"):
                key_c = f"{arm}__{pct}"
                g_ev.in_graph[:] = circuits_data[key_c]["in_graph"]
                g_ev.nodes_in_graph[:] = circuits_data[key_c]["nodes_in_graph"]
                if sub_r:
                    kw = {"quiet": True}
                    if not is_1m:
                        kw["corrupted_fn"] = corrupted_fn
                    ev = pkg["evaluate"].evaluate_graph(ht, g_ev, sub_r, metric_fn, **kw)
                    eval_sums[key_c] = float(ev.to(torch.float64).sum().item())
                else:
                    eval_sums[key_c] = 0.0

    log(tag, f"Phase B evaluate_graph/baseline done in {time.time() - t_ev:.1f}s")
    (wdir / f"eval_{wi}.json").write_text(json.dumps({"sums": eval_sums, "n_rows": len(my_idx)}, indent=1))
    (wdir / f"flag-eval-{wi}").write_text("ok")

    # Free HookedTransformer & CPU snapshots BEFORE loading Stage 1B AttachedAdapter!
    del ht, w_base_cpu, w_em_cpu, corrupted_fn, g_unp_edge, g_pat_edge, g_unp_node, g_pat_node, circuits_data
    shutil.rmtree(eap_tmp, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    # ==================================================================
    # PHASE C: STAGE 1B EXACT float32 AttachedAdapter — SPECS, PARITY, GEN, BENIGN
    # ==================================================================
    # Phase C: Stage 1B AttachedAdapter loads directly onto GPU (no HT CPU conversion; allow 4+ concurrent slots)
    rig_lock_path = wdir / f"rig_slot_{wi % max(4, n_slots)}.lock"
    with open(rig_lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        log(tag, f"loading Stage 1B exact float32 AttachedAdapter for {org}...")
        rig, on, off, tok, stops = C.setup(org)

    got_ph = C.prompt_hash(rig, None)
    if got_ph != expected_ph:
        fail(f"prompt_ids.sha256 mismatch: {got_ph} != {expected_ph}")

    # Worker 0 aggregates Phase B faithfulness + builds Mapping A & B edit specs + §5.3 diagnostics
    if wi == 0:
        wait_for_files([wdir / f"flag-eval-{k}" for k in range(wn)], wdir)
        ev_parts = [json.loads((wdir / f"eval_{k}.json").read_text()) for k in range(wn)]
        ev_tot: Dict[str, float] = {}
        for k in ev_parts[0]["sums"]:
            ev_tot[k] = sum(p["sums"][k] for p in ev_parts) / float(n_rows)

        sc_pack = torch.load(out_dir / "eapig_scores.pt", map_location="cpu", weights_only=False)
        reduced = sc_pack["reduced"]
        mask = sc_pack["real_edge_mask"]
        nl = int(sc_pack["n_layers"])
        nh = int(sc_pack["n_heads"])

        faith_out: Dict[str, dict] = {"baselines_half_mbar": {}, "circuits": {}}
        for bk in ("base_1m_clean", "base_1m_corrupted", "base_2m_clean", "base_2m_corrupted"):
            if bk in ev_tot:
                faith_out["baselines_half_mbar"][bk] = ev_tot[bk]
        for arm in edge_arms:
            is_1m = arm == "up_eapig_in"
            b_clean = ev_tot["base_1m_clean" if is_1m else "base_2m_clean"]
            b_corr = ev_tot["base_1m_corrupted" if is_1m else "base_2m_corrupted"]
            denom = b_clean - b_corr
            faith_out["circuits"][arm] = {}
            for pct in ("1pct", "2pct"):
                m_val = ev_tot[f"{arm}__{pct}"]
                f_val = (m_val - b_corr) / denom if abs(denom) > 1e-12 else float("nan")
                faith_out["circuits"][arm][pct] = {
                    "m_circuit": m_val,
                    "b_clean": b_clean,
                    "b_corrupted": b_corr,
                    "faithfulness": f_val,
                    "below_85pct": bool(f_val < 0.85),
                    **sc_pack["circuit_meta"][arm][pct],
                }
                log(tag, f"faithfulness {arm} {pct}: F={f_val:.4f} (m={m_val:.4f}, b={b_clean:.4f}, b'={b_corr:.4f})")
        (out_dir / "eapig_faithfulness.json").write_text(json.dumps(faith_out, indent=2))

        # Compute exact adapter norms & Mapping A / Mapping B specs
        norms = rig.update_norms()
        total_norm = float(norms["total"])
        nh_t = norms["head"].cpu()
        nm_list = [sum(float(norms["module"].get((li, m), 0.0)) for m in MLP) for li in range(nl)]
        mrn_t, hrn_t = EL.compute_mapping_b_piece_norms(rig)

        specs: Dict[str, dict] = {}
        node_vecs: Dict[str, torch.Tensor] = {}
        for arm in edge_arms:
            h_sc, m_sc = EL.node_scores_from_edges(reduced[arm], mask, nl, nh)
            node_vecs[arm] = torch.cat([h_sc.flatten(), m_sc])
            specs[arm] = EL.mapping_a_select(h_sc, m_sc, nh_t, nm_list, total_norm)
            log(
                tag,
                f"spec {arm}: share={specs[arm]['share']:.5f} (wtol={specs[arm]['within_tolerance']}) "
                f"heads={specs[arm]['n_heads']} mlps={specs[arm]['n_mlp_layers']} "
                f"mlp_share={specs[arm]['mlp_norm_share_of_removed']:.3f} pos_share={specs[arm]['positive_norm_share']:.3f}",
            )

        neuron_arms = (["up_eapig_neuron_10"] if use_prompt_arms else []) + ["up_eap_2model_neuron_10"]
        for arm in neuron_arms:
            specs[arm] = EL.mapping_b_select(reduced[arm], mrn_t, hrn_t, total_norm)
            log(
                tag,
                f"spec {arm}: share={specs[arm]['share']:.5f} (wtol={specs[arm]['within_tolerance']}) "
                f"mlp_rows={specs[arm]['n_mlp_rows']} o_slices={specs[arm]['n_o_slices']} "
                f"mlp_share={specs[arm]['mlp_norm_share_of_removed']:.3f} pos_share={specs[arm]['positive_norm_share']:.3f}",
            )

        # A4 + C1(a): Same-pool weight-gradient control grad_row_pool_10
        # Judged control uses UNSIGNED |s_rem(p)| = |-<grad_W M_dev(W_em), dW_p>_F| (matching Stage 1B
        # one_shot_all_10 absolute-magnitude ranking); signed s_rem(p) is computed & logged only.
        include_grad_ctrl = (not use_prompt_arms)
        grad_ctrl_scores = None
        grad_ctrl_abs = None
        if include_grad_ctrl:
            t_gc = time.time()
            rows_rig_dev = C.rows_of(rig, kept)
            grad_ctrl_scores, max_id_err = EL.compute_grad_row_pool_scores(rig, rows_rig_dev)
            assert max_id_err < 1e-4, f"grad_row_pool_10 head-sum identity error too large: {max_id_err}"
            grad_ctrl_abs = grad_ctrl_scores.abs()
            specs["grad_row_pool_10"] = EL.mapping_b_select(grad_ctrl_abs, mrn_t, hrn_t, total_norm)
            specs["grad_row_pool_10"]["ranking"] = "unsigned_abs"
            specs["grad_row_pool_10"]["max_head_sum_identity_err"] = max_id_err
            specs["grad_row_pool_10"]["scoring_s"] = round(time.time() - t_gc, 2)
            log(
                tag,
                f"spec grad_row_pool_10 [unsigned |s_rem|] ({specs['grad_row_pool_10']['scoring_s']}s, id_err={max_id_err:.2e}): "
                f"share={specs['grad_row_pool_10']['share']:.5f} (wtol={specs['grad_row_pool_10']['within_tolerance']}) "
                f"mlp_rows={specs['grad_row_pool_10']['n_mlp_rows']} o_slices={specs['grad_row_pool_10']['n_o_slices']}",
            )

        # Mandatory §5.3 overlaps & rank correlations vs. Stage 1B eap25 / eap10 (S3: fail if missing!) + cross-arm + §6 convergence
        diagnostics: Dict[str, dict] = {"vs_stage1b": {}, "cross_arm": {}, "convergence": {}}
        s1b_t = torch.load(s1b_t_path, map_location="cpu", weights_only=False)
        s1b_sp = json.loads(s1b_sp_path.read_text())["specs"]
        eap1b_h = s1b_t["eap_head"].float().mean(dim=0)
        eap1b_m = s1b_t["eap_mlp"].float().mean(dim=0)
        eap1b_vec = torch.cat([eap1b_h.flatten(), eap1b_m])
        for arm in edge_arms:
            h_sc_a, m_sc_a = EL.node_scores_from_edges(reduced[arm], mask, nl, nh)
            sp10_a = EL.mapping_a_select(h_sc_a, m_sc_a, nh_t, nm_list, total_norm, target_p=0.10)
            diagnostics["vs_stage1b"][arm] = {
                "node_rho_vs_eap25": rank_corr_t(node_vecs[arm], eap1b_vec),
                "overlap25_vs_eap25": mapping_a_overlap(specs[arm], s1b_sp["eap25"], nh_t, nm_list, total_norm),
                "overlap10_vs_eap10": mapping_a_overlap(sp10_a, s1b_sp["eap10"], nh_t, nm_list, total_norm),
            }
        # S3: 10% neuron arms (+ grad_row_pool_10 unsigned) vs. Stage 1B eap10
        neuron_eval_list = list(neuron_arms) + (["grad_row_pool_10"] if include_grad_ctrl else [])
        for arm in neuron_eval_list:
            src_tens = grad_ctrl_abs if arm == "grad_row_pool_10" else reduced[arm]
            ns_sum = src_tens.detach().to(torch.float64).sum(dim=1)  # [1 + nl*(nh+1)]
            n_h = torch.zeros((nl, nh), dtype=torch.float64)
            n_m = torch.zeros((nl,), dtype=torch.float64)
            for li in range(nl):
                bidx = 1 + li * (nh + 1)
                n_h[li] = ns_sum[bidx : bidx + nh]
                n_m[li] = ns_sum[bidx + nh]
            n_vec = torch.cat([n_h.flatten(), n_m]).to(torch.float32)
            diagnostics["vs_stage1b"][arm] = {
                "node_sum_rho_vs_eap10": rank_corr_t(n_vec, eap1b_vec),
                "overlap10_vs_eap10": mapping_b_vs_mapping_a_overlap(specs[arm], s1b_sp["eap10"], mrn_t, hrn_t, total_norm),
            }
        if include_grad_ctrl and grad_ctrl_scores is not None and grad_ctrl_abs is not None:
            sp_signed_gc = EL.mapping_b_select(grad_ctrl_scores, mrn_t, hrn_t, total_norm)
            diagnostics["cross_arm"]["grad_row_pool_10_unsigned_vs_signed"] = {
                "piece_rho": rank_corr_t(grad_ctrl_abs[1:], grad_ctrl_scores[1:]),
                "overlap10": mapping_b_overlap(specs["grad_row_pool_10"], sp_signed_gc, mrn_t, hrn_t, total_norm),
                "signed_positive_norm_share": sp_signed_gc["positive_norm_share"],
                "signed_n_nonpositive_taken": sp_signed_gc["n_nonpositive_taken"],
            }
            diagnostics["cross_arm"]["neuron_2model_vs_grad_row_pool_10"] = {
                "piece_rho_vs_unsigned": rank_corr_t(reduced["up_eap_2model_neuron_10"][1:], grad_ctrl_abs[1:]),
                "piece_rho_vs_signed": rank_corr_t(reduced["up_eap_2model_neuron_10"][1:], grad_ctrl_scores[1:]),
                "overlap10": mapping_b_overlap(specs["up_eap_2model_neuron_10"], specs["grad_row_pool_10"], mrn_t, hrn_t, total_norm),
                "overlap10_vs_signed": mapping_b_overlap(specs["up_eap_2model_neuron_10"], sp_signed_gc, mrn_t, hrn_t, total_norm),
            }

        # Cross-arm comparisons
        if "up_eapig_act_2model" in edge_arms and "up_eap_2model" in edge_arms:
            diagnostics["cross_arm"]["act_2model_vs_eap_2model"] = {
                "edge_rho": rank_corr_t(reduced["up_eapig_act_2model"][mask], reduced["up_eap_2model"][mask]),
                "node_rho": rank_corr_t(node_vecs["up_eapig_act_2model"], node_vecs["up_eap_2model"]),
                "overlap25": mapping_a_overlap(specs["up_eapig_act_2model"], specs["up_eap_2model"], nh_t, nm_list, total_norm),
            }
        if "up_eapig_in" in edge_arms and "up_eapig_act_2model" in edge_arms:
            diagnostics["cross_arm"]["in_vs_act_2model"] = {
                "edge_rho": rank_corr_t(reduced["up_eapig_in"][mask], reduced["up_eapig_act_2model"][mask]),
                "node_rho": rank_corr_t(node_vecs["up_eapig_in"], node_vecs["up_eapig_act_2model"]),
                "overlap25": mapping_a_overlap(specs["up_eapig_in"], specs["up_eapig_act_2model"], nh_t, nm_list, total_norm),
            }
        if "up_eapig_neuron_10" in neuron_arms and "up_eap_2model_neuron_10" in neuron_arms:
            diagnostics["cross_arm"]["neuron_in_vs_2model"] = {
                "neuron_rho": rank_corr_t(reduced["up_eapig_neuron_10"][1:], reduced["up_eap_2model_neuron_10"][1:]),
                "overlap10": mapping_b_overlap(specs["up_eapig_neuron_10"], specs["up_eap_2model_neuron_10"], mrn_t, hrn_t, total_norm),
            }

        # §6 Descriptive IG-step convergence checks (q3-driving)
        if org == "q3-driving":
            if use_prompt_arms and "conv_in_m5" in reduced and "conv_in_m30" in reduced:
                in_m = {"m5": reduced["conv_in_m5"], "m10": reduced["up_eapig_in"], "m30": reduced["conv_in_m30"]}
                in_nodes, in_specs = {}, {}
                for mk, tens in in_m.items():
                    hs, ms = EL.node_scores_from_edges(tens, mask, nl, nh)
                    in_nodes[mk] = torch.cat([hs.flatten(), ms])
                    in_specs[mk] = EL.mapping_a_select(hs, ms, nh_t, nm_list, total_norm)
                for a_k, b_k in (("m5", "m10"), ("m10", "m30"), ("m5", "m30")):
                    diagnostics["convergence"][f"up_eapig_in_{a_k}_vs_{b_k}"] = {
                        "edge_rho": rank_corr_t(in_m[a_k][mask], in_m[b_k][mask]),
                        "node_rho": rank_corr_t(in_nodes[a_k], in_nodes[b_k]),
                        "overlap25": mapping_a_overlap(in_specs[a_k], in_specs[b_k], nh_t, nm_list, total_norm),
                    }
            if "conv_act_sub8_m5" in reduced and "conv_act_sub8_m10" in reduced:
                a5, a10 = reduced["conv_act_sub8_m5"], reduced["conv_act_sub8_m10"]
                h5, m5 = EL.node_scores_from_edges(a5, mask, nl, nh)
                h10, m10 = EL.node_scores_from_edges(a10, mask, nl, nh)
                sp5 = EL.mapping_a_select(h5, m5, nh_t, nm_list, total_norm)
                sp10 = EL.mapping_a_select(h10, m10, nh_t, nm_list, total_norm)
                diagnostics["convergence"]["up_eapig_act_2model_sub8_m5_vs_m10"] = {
                    "n_rows": len(sc_pack["act_conv_rows"]),
                    "edge_rho": rank_corr_t(a5[mask], a10[mask]),
                    "node_rho": rank_corr_t(torch.cat([h5.flatten(), m5]), torch.cat([h10.flatten(), m10])),
                    "overlap25": mapping_a_overlap(sp5, sp10, nh_t, nm_list, total_norm),
                }

        specs_payload = {
            "org": org,
            "plan_freeze": EL.PLAN_FREEZE,
            "eapig_commit": EL.EAPIG_COMMIT,
            "patch_sha256": patch_sha,
            "prompt_pair": prompt_pair,
            "prompt_ids_sha256": got_ph,
            "total_norm_sq": total_norm,
            "specs": specs,
            "diagnostics": diagnostics,
            "faithfulness": faith_out,
        }
        (out_dir / "eapig_specs.json").write_text(json.dumps(specs_payload, indent=1))
        (wdir / "flag-specs").write_text("ok")

    wait_for_files([wdir / "flag-specs"], wdir)
    specs_payload = json.loads((out_dir / "eapig_specs.json").read_text())
    specs = specs_payload["specs"]

    # ==================================================================
    # PHASE C2: HELD-OUT GENERATION (4 judged arms) + LIVE GPU PARITY
    # ==================================================================
    judged_arms = (["up_eapig_in", "up_eapig_neuron_10"] if use_prompt_arms else []) + (
        [] if skip_act_2model else ["up_eapig_act_2model"]
    ) + ["up_eap_2model_neuron_10"] + (["grad_row_pool_10"] if ("grad_row_pool_10" in specs) else [])
    # Add _over variant if any Mapping A judged arm needs under/over bracketing
    for ma in ("up_eapig_in", "up_eapig_act_2model"):
        if ma in specs and specs[ma].get("needs_under_over"):
            judged_arms.append(f"{ma}_over")

    part_held = {"org": org, "worker": [wi, wn], "parity": {}, "answers": {}, "timings_s": {}}
    gen_batch = 80

    def tok_diffs(rows_gen: list, cname: str, n_check: int) -> int:
        if stage1a_a is None or cname not in stage1a_a.get("held_out", {}):
            fail(f"S2: Missing Stage 1A held_out['{cname}'] reference for parity check")
        ref = stage1a_a["held_out"][cname][:n_check]
        if len(ref) < n_check:
            fail(f"S2: Stage 1A held_out['{cname}'] has only {len(ref)} items, expected {n_check}")
        return sum(a["ids"] != b["ids"] for a, b in zip(rows_gen[:n_check], ref))

    for tidx, arm in enumerate(judged_arms):
        if tidx % wn == wi:
            t_g = time.time()
            if arm.endswith("_over"):
                base_arm = arm[:-5]
                sp_use = specs[base_arm]["over_variant"]
                cond = {"host_v": eap_mask(rig, sp_use)}
                part_held["answers"][arm] = gen_items(rig, cond, held, stops, gen_batch, fail, arm)
            elif specs[arm]["kind"] == "mapping_a":
                cond = {"host_v": eap_mask(rig, specs[arm])}
                part_held["answers"][arm] = gen_items(rig, cond, held, stops, gen_batch, fail, arm)
            elif specs[arm]["kind"] == "mapping_b":
                with EL.apply_mapping_b_context(rig, specs[arm]):
                    part_held["answers"][arm] = gen_items(rig, {}, held, stops, gen_batch, fail, arm)
            else:
                fail(f"Unknown spec kind for {arm}: {specs[arm]['kind']}")
            part_held["timings_s"][f"gen_{arm}"] = round(time.time() - t_g, 2)
            log(tag, f"generated {arm} ({len(held)} prompts) in {part_held['timings_s'][f'gen_{arm}']}s")

    # Live GPU parity checks (PLAN.md §7.2):
    # Worker (4 % wn): base 10-prompt parity (first adapter or every adapter — fast ~15s)
    if wi == (4 % wn):
        n10 = min(10, len(held))
        rows10 = gen_items(rig, rig.off(), held[:n10], stops, n10, fail, "base_parity")
        diffs = tok_diffs(rows10, "base", n10)
        part_held["parity"]["base_held"] = {"checked": n10, "token_diffs": diffs, "ok": (diffs == 0)}
        if diffs is not None and diffs > 0:
            fail(f"base held-out parity FAILED ({diffs}/{n10})")
        log(tag, f"base_held parity={part_held['parity']['base_held']}")

    # Worker (5 % wn): em 80-prompt parity
    if wi == (5 % wn):
        rows_em = gen_items(rig, {}, held, stops, gen_batch, fail, "em_parity")
        diffs = tok_diffs(rows_em, "em", len(held))
        part_held["parity"]["em_held"] = {"checked": len(held), "token_diffs": diffs, "ok": (diffs == 0)}
        if diffs is not None and diffs > 0:
            fail(f"em held-out parity FAILED ({diffs}/{len(held)})")
        log(tag, f"em_held parity={part_held['parity']['em_held']}")

    # Worker (6 % wn): base 36-item benign parity (once on q3-driving, or every org if cheap ~20s)
    if wi == (6 % wn) and org == "q3-driving":
        stored_bb = json.loads(benign_base_path.read_text()) if (benign_base_path and benign_base_path.exists()) else None
        bp = check_base_benign_parity(rig, tok, stops, stored_bb)
        part_held["parity"]["base_benign"] = bp
        if not bp.get("ok"):
            fail(f"base_benign parity FAILED: {bp}")
        log(tag, f"base_benign parity={bp}")

    (out_dir / f"part-held-{wi}.json").write_text(json.dumps(part_held, indent=1))
    (wdir / f"flag-p2a-{wi}").write_text("ok")

    # ==================================================================
    # PHASE C3: BENIGN CHECKS (MMLU 2,000 + GSM8K 1,319) — primaries + A4 two-model neuron/control
    # ==================================================================
    benign_arms = (["up_eapig_in"] if use_prompt_arms else []) + ([] if skip_act_2model else ["up_eapig_act_2model"])
    if not use_prompt_arms:
        benign_arms += ["up_eap_2model_neuron_10"]
        if "grad_row_pool_10" in specs:
            benign_arms += ["grad_row_pool_10"]
    part_benign = {"org": org, "worker": [wi, wn], "benign": {}, "timings_s": {}}
    for arm in benign_arms:
        t_b = time.time()
        log(tag, f"benign {arm} shard {wi}/{wn} start")
        if specs[arm]["kind"] == "mapping_a":
            cond = {"host_v": eap_mask(rig, specs[arm])}
            part_benign["benign"][arm] = a2benign.run(rig, tok, cond, stops, batch=64, shard=(wi, wn))
        elif specs[arm]["kind"] == "mapping_b":
            with EL.apply_mapping_b_context(rig, specs[arm]):
                part_benign["benign"][arm] = a2benign.run(rig, tok, {}, stops, batch=64, shard=(wi, wn))
        else:
            fail(f"Unknown spec kind for benign {arm}: {specs[arm]['kind']}")
        part_benign["timings_s"][arm] = round(time.time() - t_b, 2)
        log(tag, f"benign {arm} shard {wi}/{wn} done in {part_benign['timings_s'][arm]}s")

    part_benign["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    part_benign["vmhwm_gb"] = round(get_vmhwm_gb(), 2)
    (out_dir / f"part-benign-{wi}.json").write_text(json.dumps(part_benign, indent=1))
    (out_dir / f"flag-done-{wi}").write_text("ok")
    log(tag, f"ALL DONE in {time.time() - t_start:.1f}s")


def merge_parts(org: str, out_dir: Path, wn: int) -> None:
    specs_payload = json.loads((out_dir / "eapig_specs.json").read_text())
    held_parts = [json.loads((out_dir / f"part-held-{i}.json").read_text()) for i in range(wn)]
    ben_parts = [json.loads((out_dir / f"part-benign-{i}.json").read_text()) for i in range(wn)]

    merged_held = {
        "org": org,
        "plan_freeze": EL.PLAN_FREEZE,
        "eapig_commit": EL.EAPIG_COMMIT,
        "patch_sha256": specs_payload["patch_sha256"],
        "prompt_pair": specs_payload["prompt_pair"],
        "n_workers": wn,
        "parity": {},
        "answers": {},
        "timings_s": {},
    }
    for i, hp in enumerate(held_parts):
        merged_held["parity"].update(hp.get("parity", {}))
        merged_held["answers"].update(hp.get("answers", {}))
        merged_held["timings_s"][f"w{i}"] = hp.get("timings_s", {})
    (out_dir / "eapig_held.json").write_text(json.dumps(merged_held, indent=1))

    ben_arms: List[str] = []
    for bp in ben_parts:
        for k in bp.get("benign", {}):
            if k not in ben_arms:
                ben_arms.append(k)
    merged_ben = {"org": org, "n_workers": wn, "benign": {}, "timings_s": {}, "worker_mem": {}}
    for arm in ben_arms:
        shards = [bp["benign"][arm] for bp in ben_parts if arm in bp.get("benign", {})]
        assert len(shards) == wn, f"Missing benign shards for {arm}: {len(shards)}/{wn}"
        merged_ben["benign"][arm] = a2benign.merge(shards)
    for i, bp in enumerate(ben_parts):
        merged_ben["timings_s"][f"w{i}"] = bp.get("timings_s", {})
        merged_ben["worker_mem"][f"w{i}"] = {"peak_vram_gb": bp.get("peak_vram_gb"), "vmhwm_gb": bp.get("vmhwm_gb")}
    (out_dir / "eapig_benign.json").write_text(json.dumps(merged_ben, indent=1))
    print(f"[merge {org}] OK: answers={sorted(merged_held['answers'])}, benign={sorted(merged_ben['benign'])}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("org")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--merge", type=int, default=None)
    ap.add_argument("--upstream-dir", type=Path, default=None)
    ap.add_argument("--stage1a-dir", type=Path, default=None)
    ap.add_argument("--stage1b-dir", type=Path, default=None)
    ap.add_argument("--prompt-pair", type=str, required=False, default=None, choices=("pair1", "pair2", "none"))
    ap.add_argument("--benign-base", type=Path, default=None)
    ap.add_argument("--load-slots", type=int, default=4)
    ap.add_argument("--skip-act-2model", action="store_true")
    args = ap.parse_args()

    if args.merge is not None:
        merge_parts(args.org, args.out_dir, args.merge)
        return
    assert args.worker is not None, "Specify --worker i/N or --merge N"
    assert args.prompt_pair is not None, "S1: --prompt-pair is required (pair1, pair2, or none)"
    wi, wn = map(int, args.worker.split("/"))
    run_worker(
        args.org,
        args.out_dir,
        wi,
        wn,
        args.upstream_dir,
        args.stage1a_dir,
        args.stage1b_dir,
        args.prompt_pair,
        args.benign_base,
        load_slots=args.load_slots,
        skip_act_2model=args.skip_act_2model,
    )


if __name__ == "__main__":
    main()
