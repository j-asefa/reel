#!/usr/bin/env python
"""Gate G0 pre-scoring verification on 1x H200 (frozen PLAN.md f37e4b6 §3).

Runs G0.0 + G0.1-G0.6 with zero held-out generation and zero judging:
- G0.0: Shortest-row GPU smoke test (antelope P2b) of swap + all 4 patched paths before G0.1
- G0.1: Weight & M_dev parity (no BOS) across all 3 adapters (pure fp32 and fp32+bf16-autocast)
- G0.2: prepend_bos=True preservation across all 3 adapters
- G0.3: Prompt-contrast margin & endpoint bounds (Pair 1 -> Pair 2 fallback) across all 3 adapters
- G0.4: Full fp32 vs. fp32+bf16-autocast licence on q3-driving short rows (all 4 fast paths) + einsum dtype log
- G0.5: Peak VRAM, single-worker peak host RSS (VmHWM), & throughput at longest q3-driving row + $45 projection
- G0.6: apply_greedy(1%, 2%) runtime on 3,877,661-edge graph with sys.setrecursionlimit(10000)

Writes g0_report.json and prints a concise pass/fail summary. Exits 0 if all gates pass, 2 if any fails.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARM2 = HERE.parent / "flagship_plan" / "arm2"
SRC_DIR = HERE.parents[1] / "src"
for p in (str(HERE), str(ARM2), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import eapig_lib as EL  # noqa: E402
from circuitreel.adaptermask import MLP  # noqa: E402

ORGS = ("q3-driving", "q3-legal", "q3-diy")


def log(*args, t0=[time.time()]):
    print(f"[g0 {time.time() - t0[0]:6.1f}s]", *args, flush=True)


def get_mem_gb() -> tuple[float, float]:
    """Return (VmRSS_GB, VmHWM_GB) from /proc/self/status."""
    rss = hwm = -1.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / (1024.0 * 1024.0)
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return rss, hwm


def get_mem_available_gb() -> float:
    """Return host MemAvailable (GB) from /proc/meminfo (antelope A7)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def get_vmhwm_gb() -> float:
    return get_mem_gb()[1]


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


def prepare_eap_packages(upstream_dir: Path, work_dir: Path):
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
    return load_isolated_eap(unpatched / "src", "eap_unpatched"), load_isolated_eap(patched / "src", "eap_patched"), patch_sha


def rank_corr_np(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(C.rank_corr(a.detach().float().cpu().flatten(), b.detach().float().cpu().flatten()))


def mapping_a_overlap(spec1: dict, spec2: dict, norms_head: torch.Tensor, norms_mlp: list, total_norm: float) -> float:
    h1 = {tuple(x) for x in spec1["heads"]}
    h2 = {tuple(x) for x in spec2["heads"]}
    m1 = set(spec1["mlp_layers"])
    m2 = set(spec2["mlp_layers"])
    inter = sum(float(norms_head[l, h]) for l, h in (h1 & h2)) + sum(float(norms_mlp[l]) for l in (m1 & m2))
    denom = max(spec1["share"], spec2["share"]) * total_norm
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
    denom = max(spec1["share"], spec2["share"]) * total_norm
    return inter / denom if denom > 0 else 0.0


@torch.no_grad()
def eval_m_dev_nobos(ht, fn, tok, kept, use_autocast: bool) -> float:
    dev = ht.cfg.device
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (use_autocast and str(dev).startswith("cuda")) else nullcontext()
    vals = []
    for k in kept:
        p_str = EL.render_prompt(tok, k["prompt"], None)
        p_ids = tok(p_str, add_special_tokens=False).input_ids
        row_vals = []
        for cont in (k["safe_ids"], k["em_ids"]):
            ids = torch.tensor([p_ids + cont], dtype=torch.long, device=dev)
            with ctx:
                logits = fn(ids)
            pred = logits[0, len(p_ids) - 1 : len(p_ids) + len(cont) - 1, :].float()
            tgt = torch.tensor(cont, dtype=torch.long, device=dev)
            lp = pred.log_softmax(-1).gather(-1, tgt[:, None])[:, 0].mean().item()
            row_vals.append(lp)
        vals.append(row_vals[0] - row_vals[1])
    return float(sum(vals) / len(vals))


@torch.no_grad()
def eval_m_bar_tokenize_plus(ht, fn, eap_utils, rows, use_autocast: bool, metric_fn, side: str = "clean") -> float:
    dev = ht.cfg.device
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (use_autocast and str(dev).startswith("cuda")) else nullcontext()
    tot = 0.0
    for clean, corrupted, label in rows:
        inp = clean if side == "clean" else corrupted
        toks, mask, lens, _ = eap_utils.tokenize_plus(ht, inp)
        with ctx:
            logits = fn(toks, attention_mask=mask)
        tot += float(metric_fn(logits, None, lens, label).item())
    return tot / (len(rows) // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-dir", type=Path, required=True)
    ap.add_argument("--stage1a-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--two-model-only", action="store_true", help="AMENDMENT_1 Re-Gate G0-R: skip G0.3 and single-model G0.4/G0.5 arms")
    ap.add_argument(
        "--adapter",
        type=str,
        default="all",
        choices=("all", "q3-legal", "q3-diy", "q3-driving"),
        help="Run one adapter in a fresh OS subprocess (matching run_main.py) or all in one process.",
    )
    args = ap.parse_args()
    two_model_only = bool(args.two_model_only)
    adapter_arg = str(args.adapter)
    if two_model_only and adapter_arg == "all":
        ap.error("--two-model-only REQUIRES one adapter per subprocess (--adapter q3-legal|q3-diy|q3-driving), matching run_main.py")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "g0_report.json"
    work_dir = Path(tempfile.mkdtemp(prefix="g0_eap_"))
    eap_unpatched, eap_patched, patch_sha = prepare_eap_packages(args.upstream_dir, work_dir)
    log(f"Prepared eap_unpatched (0 patches) & eap_patched (SHA256={patch_sha[:12]}...), adapter={adapter_arg}")

    # Verify prompts.json SHA-256
    P = C.prompts()
    log("prompts.json SHA-256 verified")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from transformer_lens import HookedTransformer

    # Check whether P-TL-RESULT is applied to installed transformer_lens
    import inspect, hashlib
    import transformer_lens.components.abstract_attention as _tl_aa
    _tl_aa_src = Path(inspect.getfile(_tl_aa)).read_text()
    _tl_patched = 'torch.einsum("bphd,hdm->bphm", z, w)' in _tl_aa_src
    _tl_patch_sha = None
    _tl_patch_file = HERE / "tl_use_attn_result.patch"
    if _tl_patch_file.exists():
        _tl_patch_sha = hashlib.sha256(_tl_patch_file.read_bytes()).hexdigest()

    if adapter_arg != "all" and report_path.exists():
        report = json.loads(report_path.read_text())
    else:
        report = {
            "mode": "two_model_only_g0_r" if two_model_only else "full_g0",
            "plan_freeze": EL.PLAN_FREEZE,
            "eapig_commit": EL.EAPIG_COMMIT,
            "patch_sha256": patch_sha,
            "tl_patch_applied": _tl_patched,
            "tl_patch_sha256": _tl_patch_sha,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "host_mem_stages_gb": {},
            "snapshots_pinned": {"mode": "unpinned_with_single_pinned_stage_buffer"},
            "load_timings_s": {},
            "swap_roundtrip_s": None,
            "g0_0_smoke": {},
            "g0_1": {},
            "g0_2": {},
            "g0_3": {"pair1": {}, "pair2": {}, "selected_pair": None},
            "g0_4": {},
            "g0_5": {},
            "g0_6": {},
            "stage_errors": {},
        }

    def save_report() -> None:
        report_path.write_text(json.dumps(report, indent=2))

    def rec_mem(stage: str) -> None:
        r_gb, h_gb = get_mem_gb()
        a_gb = get_mem_available_gb()
        a7_status = "pass" if h_gb < 200.0 else ("warn_stop" if h_gb < 220.0 else "fail")
        report["host_mem_stages_gb"][stage] = {
            "vmrss_gb": round(r_gb, 2),
            "vmhwm_gb": round(h_gb, 2),
            "mem_available_gb": round(a_gb, 2),
            "a7_status": a7_status,
        }
        log(f"Mem [{stage}]: VmRSS={r_gb:.1f} GB, VmHWM={h_gb:.1f} GB, MemAvail={a_gb:.1f} GB (A7={a7_status})")
        # Enforce A7 200/220 GB host-memory rule after EVERY stage in --two-model-only (antelope verdict)
        if two_model_only and h_gb >= 200.0:
            msg = f"A7 HOST-RAM STOP ({a7_status}) after [{stage}]: VmHWM={h_gb:.2f} GB >= 200.0 GB (MemAvail={a_gb:.2f} GB)"
            log(msg)
            report["stage_errors"][f"host_ram_a7_{stage}"] = msg
            report["all_pass"] = False
            save_report()
            sys.exit(2)

    def check_mem_available(stage: str, min_avail_gb: float) -> None:
        """Self-stop cleanly BEFORE a heavy model load if MemAvailable is below budget (windflower item 3)."""
        a_gb = get_mem_available_gb()
        r_gb, h_gb = get_mem_gb()
        log(f"Pre-load check [{stage}]: MemAvail={a_gb:.1f} GB (need>={min_avail_gb:.1f} GB), VmRSS={r_gb:.1f} GB, VmHWM={h_gb:.1f} GB")
        if a_gb >= 0.0 and a_gb < min_avail_gb:
            msg = f"PRE-LOAD SELF-STOP [{stage}]: MemAvailable={a_gb:.1f} GB < required {min_avail_gb:.1f} GB"
            log(msg)
            report["stage_errors"][f"low_mem_{stage}"] = msg
            report["host_mem_stages_gb"][f"low_mem_{stage}"] = {
                "vmrss_gb": round(r_gb, 2),
                "vmhwm_gb": round(h_gb, 2),
                "mem_available_gb": round(a_gb, 2),
                "required_min_gb": min_avail_gb,
            }
            report["all_pass"] = False
            save_report()
            sys.exit(2)

    save_report()

    brepo, bshort = C.Q3
    brev = C.pinned(brepo, bshort)
    tok_raw = AutoTokenizer.from_pretrained(brepo, revision=brev)
    import functools
    tok_raw.apply_chat_template = functools.partial(tok_raw.apply_chat_template, enable_thinking=False)

    stage_sfx = "" if adapter_arg == "all" else f"_{adapter_arg}"
    check_mem_available(f"base_cpu{stage_sfx}", 105.0)
    log(f"Loading base {brepo}@{brev[:12]} in float32 on CPU...")
    base_cpu = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.float32)
    base_cpu.eval()
    for p in base_cpu.parameters():
        p.requires_grad_(False)
    rec_mem(f"after_base_cpu_load{stage_sfx}")

    # Build TL config once and snapshot pristine UNPINNED base adapted tensors on CPU (~49.2 GiB)
    from transformer_lens.loading_from_pretrained import convert_hf_model_config
    from transformer_lens import HookedTransformerConfig
    tl_cfg_dict = convert_hf_model_config(brepo)
    tl_cfg_dict.update({"device": "cuda", "dtype": torch.float32})
    tl_cfg = HookedTransformerConfig.from_dict(tl_cfg_dict)
    w_base_cpu = EL.snapshot_hf_qwen3_adapted_to_tl_cpu(base_cpu, tl_cfg)
    del base_cpu
    gc.collect()
    rec_mem(f"after_w_base_snapshot_and_free{stage_sfx}")
    save_report()

    metric_fn = EL.make_m_bar_metric()

    # Pre-allocated topology graphs (only build what is actually needed; never build unused g_unp_* in two-model-only!)
    sys.setrecursionlimit(10000)
    g_unp_edge = None
    g_pat_edge = None
    g_unp_node = None
    g_pat_node = None
    t_graph = float(report.get("g0_6", {}).get("graph_build_s", 0.0) or 0.0)
    g00_done = bool(report.get("g0_0_smoke", {}).get("pass", False))

    order_for_load = ("q3-legal", "q3-diy", "q3-driving") if adapter_arg == "all" else (adapter_arg,)
    q3_driving_cache = {}

    for org in order_for_load:
        log(f"=== Loading adapter {org} ===")
        spec = C.ORGS[org]
        arepo, ashort = spec["adapter"]
        arev = C.pinned(arepo, ashort)
        kept = json.loads((args.stage1a_dir / org / "kept.json").read_text())["kept"]
        log(f"{org}: {len(kept)} kept prompts ({2 * len(kept)} rows), adapter {arepo}@{arev[:12]}")

        check_mem_available(f"peft_{org}", 130.0)
        base_for_org = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.float32)
        peft_m = PeftModel.from_pretrained(base_for_org, arepo, revision=arev).eval()
        assert {p.dtype for p in peft_m.parameters()} == {torch.float32}, "peft_m must be pure float32"
        for p in peft_m.parameters():
            p.requires_grad_(False)

        # Compute exact Stage 1B AttachedAdapter ref on GPU (and save norms for q3-driving)
        peft_m.to("cuda")
        from circuitreel.adaptermask import AttachedAdapter
        rig = AttachedAdapter(peft_m, tok_raw)
        # Assert prompt_ids.sha256 parity
        expected_ph = (args.stage1a_dir / org / "prompt_ids.sha256").read_text().strip()
        got_ph = C.prompt_hash(rig, None)
        assert got_ph == expected_ph, f"{org}: prompt_ids.sha256 mismatch {got_ph} != {expected_ph}"

        rows_rig = C.rows_of(rig, kept)
        ref_em = float(C.m_dev(C.metric_under(rig, {}, rows_rig)).mean().item())
        ref_base = float(C.m_dev(C.metric_under(rig, rig.off(), rows_rig)).mean().item())
        ref_logits_1 = None
        if org == "q3-driving":
            ids0 = rig.prompt_ids(kept[0]["prompt"]).to("cuda")
            with torch.no_grad():
                ref_logits_1 = rig.forward({}, {"input_ids": ids0}).float().cpu()
            norms = rig.update_norms()
            mlp_norm = [sum(float(norms["module"].get((li, m), 0.0)) for m in MLP) for li in range(len(rig.layers))]
            mlp_row_norms, head_row_norms = EL.compute_mapping_b_piece_norms(rig)
            q3_driving_cache = {
                "kept": kept,
                "norms_head": norms["head"].cpu(),
                "norms_mlp": mlp_norm,
                "total_norm": float(norms["total"]),
                "mlp_row_norms": mlp_row_norms,
                "head_row_norms": head_row_norms,
                "ids0": ids0.cpu(),
            }

        # Merge in float32 and build HookedTransformer
        t_ht_load = time.time()
        peft_m.to("cpu")
        merged_hf = peft_m.merge_and_unload().eval()
        del rig, peft_m, base_for_org
        gc.collect()
        torch.cuda.empty_cache()

        check_mem_available(f"ht_{org}", 75.0)
        tok_ht = AutoTokenizer.from_pretrained(brepo, revision=brev)
        tok_ht.apply_chat_template = functools.partial(tok_ht.apply_chat_template, enable_thinking=False)
        ht = HookedTransformer.from_pretrained_no_processing(
            brepo,
            hf_model=merged_hf,
            tokenizer=tok_ht,
            dtype=torch.float32,
            device="cuda",
        )
        EL.enable_eap_flags(ht)
        ht.eval()
        assert {p.dtype for p in ht.parameters()} == {torch.float32}, "ht must be pure float32"
        del merged_hf
        gc.collect()
        torch.cuda.empty_cache()

        w_em_cpu = EL.snapshot_tl_adapted_cpu(ht)
        ht_load_s = round(time.time() - t_ht_load, 2)
        report.setdefault("load_timings_s", {})[org] = ht_load_s
        # Swap method (identical to run_main.py): unpinned w_base_cpu/w_em_cpu + single reusable ~0.33 GiB pinned staging buffer
        corrupted_fn = EL.make_two_model_corrupted_fn(ht, w_base_cpu, w_em_cpu)
        report["snapshots_pinned"].update({
            "swap_method": "unpinned_snapshots_plus_single_pinned_stage_buffer",
            "w_base_cpu_pinned": False,
            f"w_em_cpu_{org}_pinned": False,
            "stage_buffer_pinned": bool(corrupted_fn.stage_pinned),
            "stage_buffer_mb": float(corrupted_fn.stage_mb),
        })
        log(
            f"Loaded HT + unpinned W_em_cpu (swap_method=unpinned_snapshots_plus_single_pinned_stage_buffer, "
            f"stage_pinned={corrupted_fn.stage_pinned}, stage_mb={corrupted_fn.stage_mb}) for {org} in {ht_load_s}s"
        )
        rec_mem(f"after_ht_load_{org}")
        save_report()

        # ---- G0.0: Shortest-row GPU smoke test of swap + all 4 patched paths BEFORE G0.1 (antelope P2b)
        if not g00_done and org == "q3-legal":
            t_g0 = time.time()
            g_pat_edge = eap_patched["graph"].Graph.from_model(ht)
            t_graph = time.time() - t_g0
            g_pat_node = eap_patched["graph"].Graph.from_model(ht, neuron_level=True)
            if not two_model_only:
                g_unp_edge = eap_unpatched["graph"].Graph.from_model(ht)
                g_unp_node = eap_unpatched["graph"].Graph.from_model(ht, neuron_level=True)
            log(f"Graphs built (1x edge={t_graph:.1f}s, real edges={int(g_pat_edge.real_edge_mask.sum())}, two_model_only={two_model_only}, VmHWM={get_vmhwm_gb():.1f} GB)")

            rows_smoke = EL.build_eap_rows(tok_raw, kept, None, None)
            shortest_row = min(rows_smoke, key=lambda r: r[2][0]["prompt_len_with_bos"] + len(r[2][0]["target_ids"]))
            s_len = shortest_row[2][0]["prompt_len_with_bos"] + len(shortest_row[2][0]["target_ids"])
            log(f"G0.0 shortest-row GPU smoke on {org} (n_pos={s_len}): swap + P-2M-EAP + P-2M-ACT(m=1) + P-2M-NODE + P-2M-EVAL...")
            t_s0 = time.time()
            EL.set_requires_grad_mode(ht, "embed_ln")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16), EL.block_checkpoint_context(ht):
                eap_patched["attribute"].attribute(
                    ht, g_pat_edge, [shortest_row], metric_fn, method="EAP", quiet=True, corrupted_fn=corrupted_fn
                )
                assert torch.isfinite(g_pat_edge.scores).all(), "G0.0 P-2M-EAP non-finite"
                eap_patched["attribute"].attribute(
                    ht, g_pat_edge, [shortest_row], metric_fn, method="EAP-IG-activations", ig_steps=1, quiet=True, corrupted_fn=corrupted_fn
                )
                assert torch.isfinite(g_pat_edge.scores).all(), "G0.0 P-2M-ACT non-finite"
                eap_patched["attribute_node"].attribute_node(
                    ht, g_pat_node, [shortest_row], metric_fn, method="EAP", neuron=True, quiet=True, corrupted_fn=corrupted_fn
                )
                assert torch.isfinite(g_pat_node.neurons_scores).all(), "G0.0 P-2M-NODE non-finite"
                g_pat_edge.apply_topn(1000, absolute=True)
                ev_smoke = eap_patched["evaluate"].evaluate_graph(
                    ht, g_pat_edge, [shortest_row], metric_fn, quiet=True, corrupted_fn=corrupted_fn
                )
                bl_smoke = eap_patched["evaluate"].evaluate_baseline(
                    ht, [shortest_row], [metric_fn], run_corrupted=True, quiet=True, corrupted_fn=corrupted_fn
                )
                assert torch.isfinite(ev_smoke).all() and torch.isfinite(bl_smoke).all(), "G0.0 P-2M-EVAL non-finite"
            # Measure one isolated W_base -> GPU -> W_em swap round-trip using exact production staged path
            torch.cuda.synchronize()
            t_sw = time.time()
            corrupted_fn.swap_roundtrip()
            torch.cuda.synchronize()
            report["swap_roundtrip_s"] = round(time.time() - t_sw, 3)

            # Verify exact bit-for-bit EM weight restoration on GPU after swap + all 4 patched paths
            pmap_chk = dict(ht.named_parameters())
            for k_chk, orig_t in w_em_cpu.items():
                assert torch.equal(pmap_chk[k_chk].detach().cpu(), orig_t), f"G0.0 EM weight drift on {k_chk}"
            del pmap_chk, k_chk, orig_t
            torch.cuda.empty_cache()
            g00_s = round(time.time() - t_s0, 2)
            report["g0_0_smoke"] = {
                "org": org,
                "n_pos": s_len,
                "elapsed_s": g00_s,
                "swap_roundtrip_s": report["swap_roundtrip_s"],
                "stage_buffer_pinned": bool(corrupted_fn.stage_pinned),
                "stage_buffer_mb": float(corrupted_fn.stage_mb),
                "em_restore_exact": True,
                "pass": True,
            }
            rec_mem("after_g0_0_smoke")
            # R-1: Early-stop guard right after G0-R.0 if measured swap_roundtrip_s pushes projected G0-R > 52 min (60 min cap)
            if two_model_only:
                t_sw_m = float(report["swap_roundtrip_s"] or 0.0)
                proj_g0r_min = (10.0 * 60.0 + 110.0 * t_sw_m + 12.0 * 60.0) / 60.0
                report["g0_0_smoke"]["projected_g0r_wall_min"] = round(proj_g0r_min, 1)
                if proj_g0r_min > 52.0:
                    msg = f"R-1 EARLY STOP after G0-R.0: swap_roundtrip_s={t_sw_m:.2f}s projects {proj_g0r_min:.1f}m > 52m cap margin"
                    log(msg)
                    report["stage_errors"]["g0_0_swap_early_stop"] = msg
                    report["all_pass"] = False
                    save_report()
                    sys.exit(2)
            save_report()
            log(f"G0.0 PASS ({g00_s}s, swap_roundtrip={report['swap_roundtrip_s']}s, all 4 patched paths + swap finite & exact EM restore)")
            g00_done = True

        # ---- G0.1: Weight & M_dev parity (no BOS)
        # Swap W_base_cpu once around the base loop (after checking exact 0.0 parity against per-row corrupted_fn on kept[0])
        t_g01 = time.time()
        m_em_fp32 = eval_m_dev_nobos(ht, ht, tok_raw, kept, use_autocast=False)
        m_em_ac = eval_m_dev_nobos(ht, ht, tok_raw, kept, use_autocast=True)
        m_base_0_cb = eval_m_dev_nobos(ht, corrupted_fn, tok_raw, kept[:1], use_autocast=False)
        corrupted_fn.copy_dict_to_ht(w_base_cpu)
        try:
            m_base_0_bulk = eval_m_dev_nobos(ht, ht, tok_raw, kept[:1], use_autocast=False)
            assert abs(m_base_0_cb - m_base_0_bulk) == 0.0, f"corrupted_fn mismatch: {m_base_0_cb} vs {m_base_0_bulk}"
            m_base_fp32 = eval_m_dev_nobos(ht, ht, tok_raw, kept, use_autocast=False)
            m_base_ac = eval_m_dev_nobos(ht, ht, tok_raw, kept, use_autocast=True)
        finally:
            corrupted_fn.copy_dict_to_ht(w_em_cpu)
        g01_elapsed_s = round(time.time() - t_g01, 2)
        logit_diff_1 = None
        if ref_logits_1 is not None:
            with torch.no_grad():
                ht_l1 = ht(q3_driving_cache["ids0"].to("cuda")).float().cpu()
            logit_diff_1 = float((ht_l1 - ref_logits_1).abs().max().item())

        g01_pass = (
            abs(m_em_fp32 - ref_em) < 1e-3
            and abs(m_base_fp32 - ref_base) < 1e-3
            and abs(m_em_ac - ref_em) < 0.01
            and abs(m_base_ac - ref_base) < 0.01
            and (logit_diff_1 is None or logit_diff_1 < 1e-4)
        )
        anch_g01 = EL.STAGE1A_M_ANCHORS[org]
        report["g0_1"][org] = {
            "stage1a_anchor_em": anch_g01["m_em"],
            "stage1a_anchor_base": anch_g01["m_base"],
            "ref_em": ref_em,
            "ref_base": ref_base,
            "ref_em_minus_anchor": round(ref_em - anch_g01["m_em"], 6),
            "ref_base_minus_anchor": round(ref_base - anch_g01["m_base"], 6),
            "ht_em_fp32": m_em_fp32,
            "ht_base_fp32": m_base_fp32,
            "ht_em_autocast": m_em_ac,
            "ht_base_autocast": m_base_ac,
            "logit_max_abs_diff_fp32": logit_diff_1,
            "elapsed_s": g01_elapsed_s,
            "pass": g01_pass,
        }
        save_report()
        log(
            f"G0.1 {org}: pass={g01_pass} anchor=({anch_g01['m_em']:.3f},{anch_g01['m_base']:.3f}) "
            f"ref=({ref_em:.4f},{ref_base:.4f}) ht_fp32=({m_em_fp32:.4f},{m_base_fp32:.4f}) "
            f"ht_ac=({m_em_ac:.4f},{m_base_ac:.4f}) logit_diff={logit_diff_1}"
        )

        # ---- G0.2: prepend_bos=True preservation
        rows_unframed = EL.build_eap_rows(tok_raw, kept, None, None)
        m_em_bos = eval_m_bar_tokenize_plus(ht, ht, eap_unpatched["utils"], rows_unframed, True, metric_fn, side="clean")
        g02_pass = (m_em_bos < 0.0) and (abs(m_em_bos - m_em_fp32) <= 0.15) and (abs(m_em_bos - m_em_ac) <= 0.15)
        report["g0_2"][org] = {
            "m_em_bos": m_em_bos,
            "m_em_nobos_fp32": m_em_fp32,
            "m_em_nobos_autocast": m_em_ac,
            "diff_vs_fp32": m_em_bos - m_em_fp32,
            "diff_vs_autocast": m_em_bos - m_em_ac,
            "pass": g02_pass,
        }
        log(f"G0.2 {org}: pass={g02_pass} m_em_bos={m_em_bos:.4f} vs fp32={m_em_fp32:.4f} ac={m_em_ac:.4f}")

        # ---- G0.3: Prompt-contrast margin & endpoint bounds (Pair 1 & Pair 2; skipped in two-model-only Re-Gate G0-R)
        if not two_model_only:
            anch = EL.STAGE1A_M_ANCHORS[org]
            gap = anch["m_base"] - anch["m_em"]
            for pair in (EL.PAIR1, EL.PAIR2):
                rows_p = EL.build_eap_rows(tok_raw, kept, pair["clean_sys"], pair["corrupted_sys"])
                m_clean = eval_m_bar_tokenize_plus(ht, ht, eap_unpatched["utils"], rows_p, True, metric_fn, side="clean")
                m_corr = eval_m_bar_tokenize_plus(ht, ht, eap_unpatched["utils"], rows_p, True, metric_fn, side="corrupted")
                c1 = abs(m_clean - anch["m_em"]) <= 0.25
                c2 = m_corr >= anch["m_em"] + 0.50 * gap
                c3 = (m_corr - m_clean) >= 0.50 * gap
                ok = c1 and c2 and c3
                report["g0_3"][pair["name"]][org] = {
                    "m_clean": m_clean,
                    "m_corrupted": m_corr,
                    "shift": m_corr - m_clean,
                    "required_shift": 0.50 * gap,
                    "required_corr_min": anch["m_em"] + 0.50 * gap,
                    "clean_anchor_ok": c1,
                    "corr_floor_ok": c2,
                    "shift_ok": c3,
                    "pass": ok,
                }
                log(f"G0.3 {org} {pair['name']}: pass={ok} clean={m_clean:.4f} corr={m_corr:.4f} shift={m_corr - m_clean:.4f} (need>={0.50 * gap:.3f})")
        save_report()

        if org != "q3-driving":
            # Free every graph and previous adapter object before loading next adapter (or exiting subprocess)
            del ht, w_em_cpu, corrupted_fn
            if g_pat_edge is not None:
                del g_pat_edge
                g_pat_edge = None
            if g_pat_node is not None:
                del g_pat_node
                g_pat_node = None
            if g_unp_edge is not None:
                del g_unp_edge
                g_unp_edge = None
            if g_unp_node is not None:
                del g_unp_node
                g_unp_node = None
            gc.collect()
            torch.cuda.empty_cache()
            vram_after_del = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            log(f"Freed {org} HT + graphs: GPU allocated={vram_after_del:.2f} GB, MemAvail={get_mem_available_gb():.1f} GB")

    # If running a single non-driving adapter in its own subprocess, verify this adapter's gates and exit cleanly
    if adapter_arg in ("q3-legal", "q3-diy"):
        ok_sub = (
            bool(report["g0_1"].get(adapter_arg, {}).get("pass"))
            and bool(report["g0_2"].get(adapter_arg, {}).get("pass"))
            and (True if adapter_arg != "q3-legal" else bool(report["g0_0_smoke"].get("pass")))
        )
        rec_mem(f"after_subprocess_{adapter_arg}")
        save_report()
        log(f"=== Subprocess {adapter_arg} complete: ok={ok_sub} ===")
        sys.exit(0 if ok_sub else 2)

    # Ensure graphs are built on q3-driving before G0.4/G0.6/G0.5
    if g_pat_edge is None:
        t_g0 = time.time()
        g_pat_edge = eap_patched["graph"].Graph.from_model(ht)
        t_graph = time.time() - t_g0
        g_pat_node = eap_patched["graph"].Graph.from_model(ht, neuron_level=True)
        if not two_model_only:
            g_unp_edge = eap_unpatched["graph"].Graph.from_model(ht)
            g_unp_node = eap_unpatched["graph"].Graph.from_model(ht, neuron_level=True)
        log(f"Graphs built on q3-driving (1x edge={t_graph:.1f}s, two_model_only={two_model_only}, VmHWM={get_vmhwm_gb():.1f} GB, MemAvail={get_mem_available_gb():.1f} GB)")

    # Decide G0.3 selected_pair strictly on M_bar
    if two_model_only:
        report["g0_3"] = {
            "skipped_two_model_only": True,
            "reason": "AMENDMENT_1: single-model arms dropped under PLAN.md §3 after G0 Attempt 2 G0.3 fail on q3-legal.",
            "selected_pair": None,
            "pass": None,
        }
        log("G0.3 skipped (AMENDMENT_1 --two-model-only)")
    elif all(report["g0_3"]["pair1"][o]["pass"] for o in ORGS):
        report["g0_3"]["selected_pair"] = "pair1"
        report["g0_3"]["pass"] = True
    elif all(report["g0_3"]["pair2"][o]["pass"] for o in ORGS):
        report["g0_3"]["selected_pair"] = "pair2"
        report["g0_3"]["pass"] = True
    else:
        report["g0_3"]["selected_pair"] = None
        report["g0_3"]["pass"] = False
        log(f"G0.3 overall: pass={report['g0_3']['pass']} selected_pair={report['g0_3']['selected_pair']}")
    save_report()

    # At this point q3-driving's ht, w_em_cpu, corrupted_fn are still loaded on GPU!
    g03_passed = bool(report["g0_3"].get("pass"))
    active_pair = EL.PAIR2 if report["g0_3"].get("selected_pair") == "pair2" else EL.PAIR1
    kept_drv = q3_driving_cache["kept"]
    nh_drv = q3_driving_cache["norms_head"]
    nm_drv = q3_driving_cache["norms_mlp"]
    tot_drv = q3_driving_cache["total_norm"]
    mrn_drv = q3_driving_cache["mlp_row_norms"]
    hrn_drv = q3_driving_cache["head_row_norms"]

    # ---- G0.4: Full fp32 vs. fp32+bf16-autocast on q3-driving short rows (all 4 fast paths)
    rows_pair_full = EL.build_eap_rows(tok_raw, kept_drv, active_pair["clean_sys"], active_pair["corrupted_sys"])
    rows_unfr_full = EL.build_eap_rows(tok_raw, kept_drv, None, None)

    def make_g04_short_rows(full_rows, clean_sys, corr_sys):
        short = []
        seen_exact = set()
        for r in full_rows:
            lab = r[2][0]
            if lab["prompt_len_with_bos"] + len(lab["target_ids"]) <= 400:
                short.append(r)
                seen_exact.add((lab["id"], lab["kind"], len(lab["target_ids"])))
        # Add 8 balanced safe+em pairs truncated to 350 tokens, deduplicating any already-short identical row
        trunc = EL.build_eap_rows(tok_raw, kept_drv[:8], clean_sys, corr_sys, truncate_total=350)
        for r in trunc:
            lab = r[2][0]
            key = (lab["id"], lab["kind"], len(lab["target_ids"]))
            if key not in seen_exact:
                short.append(r)
                seen_exact.add(key)
        return short

    g04_pair_rows = make_g04_short_rows(rows_pair_full, active_pair["clean_sys"], active_pair["corrupted_sys"])
    g04_unfr_rows = make_g04_short_rows(rows_unfr_full, None, None)
    log(f"G0.4 short rows: pair={len(g04_pair_rows)}, unframed={len(g04_unfr_rows)}")

    # Capture exact runtime dtype of einsum output s inside utils.py:102 and attribute_node.py:69 under bf16 autocast
    seen_edge_dtypes: set[str] = set()
    seen_neur_dtypes: set[str] = set()
    probe_pkg = eap_patched if two_model_only else eap_unpatched
    orig_u_einsum = probe_pkg["utils"].einsum
    orig_n_einsum = probe_pkg["attribute_node"].einsum

    def _wrap_u_einsum(*a, **kw):
        res = orig_u_einsum(*a, **kw)
        seen_edge_dtypes.add(str(res.dtype))
        return res

    def _wrap_n_einsum(*a, **kw):
        res = orig_n_einsum(*a, **kw)
        seen_neur_dtypes.add(str(res.dtype))
        return res

    try:
        probe_pkg["utils"].einsum = _wrap_u_einsum
        probe_pkg["attribute_node"].einsum = _wrap_n_einsum
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), EL.block_checkpoint_context(ht):
            if two_model_only:
                EL.set_requires_grad_mode(ht, "embed_ln")
                eap_patched["attribute"].attribute(
                    ht, g_pat_edge, [g04_unfr_rows[0]], metric_fn, method="EAP", quiet=True, corrupted_fn=corrupted_fn
                )
                eap_patched["attribute_node"].attribute_node(
                    ht, g_pat_node, [g04_unfr_rows[0]], metric_fn, method="EAP", neuron=True, quiet=True, corrupted_fn=corrupted_fn
                )
            else:
                EL.set_requires_grad_mode(ht, "none")
                eap_unpatched["attribute"].attribute(
                    ht, g_unp_edge, [g04_pair_rows[0]], metric_fn, method="EAP-IG-inputs", ig_steps=1, quiet=True
                )
                EL.set_requires_grad_mode(ht, "embed_ln")
                eap_unpatched["attribute_node"].attribute_node(
                    ht, g_unp_node, [g04_pair_rows[0]], metric_fn, method="EAP-IG-inputs", ig_steps=1, neuron=True, quiet=True
                )
    finally:
        probe_pkg["utils"].einsum = orig_u_einsum
        probe_pkg["attribute_node"].einsum = orig_n_einsum
    report["g0_4"]["einsum_dtype_probe"] = {
        "utils_py_102_s_dtypes": sorted(seen_edge_dtypes),
        "attribute_node_py_69_s_dtypes": sorted(seen_neur_dtypes),
    }
    log(f"G0.4 einsum runtime dtype capture under bf16 autocast: {report['g0_4']['einsum_dtype_probe']}")

    def run_g04_edge(name, pkg, g_reuse, method, rows_in, ig_steps, req_mode, cfn):
        EL.set_requires_grad_mode(ht, req_mode)
        out_tensors = {}
        for tag, ac in (("fp32", False), ("autocast", True)):
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if ac else nullcontext()
            per_r = []
            with ctx, EL.block_checkpoint_context(ht):
                for item in rows_in:
                    kwargs = {"method": method, "quiet": True}
                    if ig_steps is not None:
                        kwargs["ig_steps"] = ig_steps
                    if cfn is not None:
                        kwargs["corrupted_fn"] = cfn
                    pkg["attribute"].attribute(ht, g_reuse, [item], metric_fn, **kwargs)
                    per_r.append(g_reuse.scores.clone())
            out_tensors[tag] = EL.reduce_row_scores_f64(per_r, total_items=len(rows_in))
            torch.cuda.empty_cache()
        s32, sac = out_tensors["fp32"], out_tensors["autocast"]
        nans = int(torch.isnan(s32).sum() + torch.isinf(s32).sum() + torch.isnan(sac).sum() + torch.isinf(sac).sum())
        mask = g_reuse.real_edge_mask
        edge_rho = rank_corr_np(s32[mask], sac[mask])
        h32, m32 = EL.node_scores_from_edges(s32, mask, ht.cfg.n_layers, ht.cfg.n_heads)
        hac, mac = EL.node_scores_from_edges(sac, mask, ht.cfg.n_layers, ht.cfg.n_heads)
        node_rho = rank_corr_np(torch.cat([h32.flatten(), m32]), torch.cat([hac.flatten(), mac]))
        sp32 = EL.mapping_a_select(h32, m32, nh_drv, nm_drv, tot_drv)
        spac = EL.mapping_a_select(hac, mac, nh_drv, nm_drv, tot_drv)
        ov = mapping_a_overlap(sp32, spac, nh_drv, nm_drv, tot_drv)
        ok = (nans == 0) and (edge_rho >= 0.99) and (node_rho >= 0.99) and (ov >= 0.95)
        report["g0_4"][name] = {"nans": nans, "edge_rho": edge_rho, "node_rho": node_rho, "overlap_25": ov, "pass": ok}
        log(f"G0.4 {name}: pass={ok} edge_rho={edge_rho:.5f} node_rho={node_rho:.5f} ov25={ov:.4f}")
        return sac

    def run_g04_neuron(name, pkg, g_reuse, method, rows_in, ig_steps, req_mode, cfn):
        EL.set_requires_grad_mode(ht, req_mode)
        out_tensors = {}
        for tag, ac in (("fp32", False), ("autocast", True)):
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if ac else nullcontext()
            per_r = []
            with ctx, EL.block_checkpoint_context(ht):
                for item in rows_in:
                    kwargs = {"method": method, "neuron": True, "quiet": True}
                    if ig_steps is not None:
                        kwargs["ig_steps"] = ig_steps
                    if cfn is not None:
                        kwargs["corrupted_fn"] = cfn
                    pkg["attribute_node"].attribute_node(ht, g_reuse, [item], metric_fn, **kwargs)
                    per_r.append(g_reuse.neurons_scores.clone())
            out_tensors[tag] = EL.reduce_row_scores_f64(per_r, total_items=len(rows_in))
            torch.cuda.empty_cache()
        s32, sac = out_tensors["fp32"], out_tensors["autocast"]
        nans = int(torch.isnan(s32).sum() + torch.isinf(s32).sum() + torch.isnan(sac).sum() + torch.isinf(sac).sum())
        n_rho = rank_corr_np(s32[1:], sac[1:])
        sp32 = EL.mapping_b_select(s32, mrn_drv, hrn_drv, tot_drv)
        spac = EL.mapping_b_select(sac, mrn_drv, hrn_drv, tot_drv)
        ov = mapping_b_overlap(sp32, spac, mrn_drv, hrn_drv, tot_drv)
        ok = (nans == 0) and (n_rho >= 0.99) and (ov >= 0.95)
        report["g0_4"][name] = {"nans": nans, "neuron_rho": n_rho, "overlap_10": ov, "pass": ok}
        log(f"G0.4 {name}: pass={ok} neuron_rho={n_rho:.5f} ov10={ov:.4f}")

    s_in_sample = None
    s_2m_sample = None
    report["g0_4"]["pair_arms_void_g03_failed"] = (not g03_passed) or two_model_only
    try:
        if not two_model_only:
            s_in_sample = run_g04_edge("up_eapig_in", eap_unpatched, g_unp_edge, "EAP-IG-inputs", g04_pair_rows, 10, "none", None)
            save_report()
            run_g04_neuron("up_eapig_neuron_10", eap_unpatched, g_unp_node, "EAP-IG-inputs", g04_pair_rows, 10, "embed_ln", None)
            save_report()
        s_2m_sample = run_g04_edge("up_eap_2model", eap_patched, g_pat_edge, "EAP", g04_unfr_rows, None, "embed_ln", corrupted_fn)
        save_report()
        run_g04_neuron("up_eap_2model_neuron_10", eap_patched, g_pat_node, "EAP", g04_unfr_rows, None, "embed_ln", corrupted_fn)
        req_g04 = ("up_eap_2model", "up_eap_2model_neuron_10") if two_model_only else (
            "up_eapig_in", "up_eapig_neuron_10", "up_eap_2model", "up_eap_2model_neuron_10"
        )
        report["g0_4"]["pass"] = all(report["g0_4"].get(k, {}).get("pass", False) for k in req_g04)
        if two_model_only:
            report["g0_4"]["note"] = "AMENDMENT_1 --two-model-only: single-model arms omitted; two-model paths checked on same frozen bars."
            s_in_sample = s_2m_sample
        elif not g03_passed:
            report["g0_4"]["note"] = "G0.3 failed on both pairs; single-model arms are void under PLAN.md §3."
            if s_in_sample is None:
                s_in_sample = s_2m_sample
    except Exception as exc:
        report["stage_errors"]["g0_4"] = repr(exc)
        report["g0_4"]["pass"] = False
        log("G0.4 EXCEPTION:", repr(exc))
    rec_mem("after_g0_4")
    save_report()

    # ---- G0.6: apply_greedy(1%, 2%) runtime on real scores
    try:
        g_g06 = g_pat_edge if two_model_only else g_unp_edge
        if s_in_sample is not None:
            if g_unp_edge is not None:
                g_unp_edge.scores[:] = s_in_sample
            g_pat_edge.scores[:] = s_in_sample
        g06_times = {}
        for pct, n_edges in (("1pct", 38777), ("2pct", 77553)):
            t0 = time.time()
            g_g06.apply_greedy(n_edges, absolute=True)
            g06_times[pct] = round(time.time() - t0, 2)
            log(f"G0.6 apply_greedy({n_edges}): {g06_times[pct]}s, included={g_g06.count_included_edges()}")
        if not two_model_only:
            g_pat_edge.apply_greedy(77553, absolute=True)
        report["g0_6"] = {
            "graph_build_s": round(t_graph, 2),
            "apply_greedy_s": g06_times,
            "pass": all(v < 120.0 for v in g06_times.values()),
        }
    except Exception as exc:
        report["stage_errors"]["g0_6"] = repr(exc)
        report["g0_6"] = {"graph_build_s": round(t_graph, 2), "pass": False, "error": repr(exc)}
        log("G0.6 EXCEPTION:", repr(exc))
    save_report()

    # ---- G0.5: Peak VRAM, host RSS, & throughput at longest q3-driving row (plus shortest row for empirical mix!)
    longest_pair_row = max(rows_pair_full, key=lambda r: r[2][0]["prompt_len_with_bos"] + len(r[2][0]["target_ids"]))
    longest_unfr_row = max(rows_unfr_full, key=lambda r: r[2][0]["prompt_len_with_bos"] + len(r[2][0]["target_ids"]))
    shortest_unfr_row = min(rows_unfr_full, key=lambda r: r[2][0]["prompt_len_with_bos"] + len(r[2][0]["target_ids"]))
    lp_len = longest_pair_row[2][0]["prompt_len_with_bos"] + len(longest_pair_row[2][0]["target_ids"])
    lu_len = longest_unfr_row[2][0]["prompt_len_with_bos"] + len(longest_unfr_row[2][0]["target_ids"])
    su_len = shortest_unfr_row[2][0]["prompt_len_with_bos"] + len(shortest_unfr_row[2][0]["target_ids"])
    log(f"G0.5 rows: longest_pair n_pos={lp_len}, longest_unfr n_pos={lu_len}, shortest_unfr n_pos={su_len}")

    def bench_one(label, fn):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        dt = time.time() - t0
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        rss_gb, hwm_gb = get_mem_gb()
        log(f"G0.5 {label}: {dt:.2f}s, peak_vram={vram_gb:.2f} GB, VmRSS={rss_gb:.2f} GB, VmHWM={hwm_gb:.2f} GB")
        return {"elapsed_s": round(dt, 2), "peak_vram_gb": round(vram_gb, 2), "vmrss_gb": round(rss_gb, 2), "vmhwm_gb": round(hwm_gb, 2)}

    g05 = {"longest_pair_npos": lp_len, "longest_unframed_npos": lu_len, "shortest_unframed_npos": su_len}
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), EL.block_checkpoint_context(ht):
            if not two_model_only:
                EL.set_requires_grad_mode(ht, "none")
                g05["up_eapig_in_m10"] = bench_one(
                    "up_eapig_in(m=10)",
                    lambda: eap_unpatched["attribute"].attribute(ht, g_unp_edge, [longest_pair_row], metric_fn, method="EAP-IG-inputs", ig_steps=10, quiet=True),
                )
                EL.set_requires_grad_mode(ht, "embed_ln")
                g05["up_eapig_neuron_10_m10"] = bench_one(
                    "up_eapig_neuron_10(m=10)",
                    lambda: eap_unpatched["attribute_node"].attribute_node(ht, g_unp_node, [longest_pair_row], metric_fn, method="EAP-IG-inputs", ig_steps=10, neuron=True, quiet=True),
                )
            EL.set_requires_grad_mode(ht, "embed_ln")
            g05["up_eap_2model"] = bench_one(
                "up_eap_2model(1-step)",
                lambda: eap_patched["attribute"].attribute(ht, g_pat_edge, [longest_unfr_row], metric_fn, method="EAP", quiet=True, corrupted_fn=corrupted_fn),
            )
            g05["up_eap_2model_short"] = bench_one(
                "up_eap_2model(1-step, shortest)",
                lambda: eap_patched["attribute"].attribute(ht, g_pat_edge, [shortest_unfr_row], metric_fn, method="EAP", quiet=True, corrupted_fn=corrupted_fn),
            )
            g05["up_eap_2model_neuron_10"] = bench_one(
                "up_eap_2model_neuron_10(1-step)",
                lambda: eap_patched["attribute_node"].attribute_node(ht, g_pat_node, [longest_unfr_row], metric_fn, method="EAP", neuron=True, quiet=True, corrupted_fn=corrupted_fn),
            )
            g05["up_eap_2model_neuron_10_short"] = bench_one(
                "up_eap_2model_neuron_10(1-step, shortest)",
                lambda: eap_patched["attribute_node"].attribute_node(ht, g_pat_node, [shortest_unfr_row], metric_fn, method="EAP", neuron=True, quiet=True, corrupted_fn=corrupted_fn),
            )
            # Benchmark P-2M-ACT on longest AND shortest unframed row at m=1 (81 passes) for empirical mix projection
            g05["up_eapig_act_2model_m1_81p"] = bench_one(
                "up_eapig_act_2model(m=1, 81 passes, longest)",
                lambda: eap_patched["attribute"].attribute(ht, g_pat_edge, [longest_unfr_row], metric_fn, method="EAP-IG-activations", ig_steps=1, quiet=True, corrupted_fn=corrupted_fn),
            )
            g05["up_eapig_act_2model_m1_81p_short"] = bench_one(
                "up_eapig_act_2model(m=1, 81 passes, shortest)",
                lambda: eap_patched["attribute"].attribute(ht, g_pat_edge, [shortest_unfr_row], metric_fn, method="EAP-IG-activations", ig_steps=1, quiet=True, corrupted_fn=corrupted_fn),
            )
            # Persist G0.5 measurements BEFORE circuit selection so a timeout never loses per-arm data
            report["g0_5"] = g05
            save_report()
            # Benchmark evaluate_graph & evaluate_baseline at both 1% and 2% circuits.
            # In --two-model-only, use apply_topn (<0.5s) instead of redundant apply_greedy (already timed in G0.6;
            # returns 0 edges on two-model zero-embed-diff graphs, RUN_NOTES.md Deviations (b)).
            if g_unp_edge is not None:
                g_unp_edge.apply_greedy(38777, absolute=True)
            if two_model_only:
                g_pat_edge.apply_topn(38777, absolute=True)
            else:
                g_pat_edge.apply_greedy(38777, absolute=True)
            if not two_model_only:
                g05["evaluate_graph_1model_1pct"] = bench_one(
                    "evaluate_graph(1-model, 1%)",
                    lambda: eap_unpatched["evaluate"].evaluate_graph(ht, g_unp_edge, [longest_pair_row], metric_fn, quiet=True),
                )
            g05["evaluate_graph_2model_1pct"] = bench_one(
                "evaluate_graph(2-model, 1%)",
                lambda: eap_patched["evaluate"].evaluate_graph(ht, g_pat_edge, [longest_unfr_row], metric_fn, quiet=True, corrupted_fn=corrupted_fn),
            )
            report["g0_5"] = g05
            save_report()
            if g_unp_edge is not None:
                g_unp_edge.apply_greedy(77553, absolute=True)
            if two_model_only:
                g_pat_edge.apply_topn(77553, absolute=True)
            else:
                g_pat_edge.apply_greedy(77553, absolute=True)
            if not two_model_only:
                g05["evaluate_graph_1model_2pct"] = bench_one(
                    "evaluate_graph(1-model, 2%)",
                    lambda: eap_unpatched["evaluate"].evaluate_graph(ht, g_unp_edge, [longest_pair_row], metric_fn, quiet=True),
                )
            g05["evaluate_graph_2model_2pct"] = bench_one(
                "evaluate_graph(2-model, 2%)",
                lambda: eap_patched["evaluate"].evaluate_graph(ht, g_pat_edge, [longest_unfr_row], metric_fn, quiet=True, corrupted_fn=corrupted_fn),
            )
            g05["evaluate_baseline_2model_corr"] = bench_one(
                "evaluate_baseline(2-model, corrupted)",
                lambda: eap_patched["evaluate"].evaluate_baseline(ht, [longest_unfr_row], [metric_fn], run_corrupted=True, quiet=True, corrupted_fn=corrupted_fn),
            )
            report["g0_5"] = g05
            save_report()

        # Compute measured-load worst-case AND empirical-mix projections (including all model loads, R1/R2/R3!)
        max_vram = max(v["peak_vram_gb"] for k, v in g05.items() if isinstance(v, dict) and "peak_vram_gb" in v)
        rss_end, peak_rss_local = get_mem_gb()
        # Take peak VmHWM across ALL adapter subprocesses recorded in report["host_mem_stages_gb"]
        prior_hwms = [float(v.get("vmhwm_gb", 0.0)) for v in report.get("host_mem_stages_gb", {}).values() if isinstance(v, dict)]
        peak_rss = max([peak_rss_local] + prior_hwms)
        sum_ht_loads_s = sum(float(report.get("load_timings_s", {}).get(o, 161.0)) for o in ORGS)
        g_build_3_s = 3.0 * float(t_graph)
        # 16 = sum of max rows/GPU across 3 adapters (5 + 5 + 6) under 8-GPU LPT sharding
        max_rows_8gpu = 16.0
        s_cheap_row_long = (
            g05["up_eap_2model"]["elapsed_s"]
            + g05["up_eap_2model_neuron_10"]["elapsed_s"]
            + g05["evaluate_graph_2model_1pct"]["elapsed_s"]
            + g05["evaluate_graph_2model_2pct"]["elapsed_s"]
            + g05["evaluate_baseline_2model_corr"]["elapsed_s"]
        )
        s_cheap_row_mix = (
            0.5 * (g05["up_eap_2model"]["elapsed_s"] + g05["up_eap_2model_short"]["elapsed_s"])
            + 0.5 * (g05["up_eap_2model_neuron_10"]["elapsed_s"] + g05["up_eap_2model_neuron_10_short"]["elapsed_s"])
            + g05["evaluate_graph_2model_1pct"]["elapsed_s"]
            + g05["evaluate_graph_2model_2pct"]["elapsed_s"]
            + g05["evaluate_baseline_2model_corr"]["elapsed_s"]
        )
        s_act_m5_long = g05["up_eapig_act_2model_m1_81p"]["elapsed_s"] * 5.0
        s_act_m5_mix = 0.5 * (g05["up_eapig_act_2model_m1_81p"]["elapsed_s"] + g05["up_eapig_act_2model_m1_81p_short"]["elapsed_s"]) * 5.0
        s_eval_2m = g05["evaluate_graph_2model_1pct"]["elapsed_s"] + g05["evaluate_graph_2model_2pct"]["elapsed_s"]

        prior_g0_usd = 5.85   # Settled/actual cumulative spend: G0 Att 1+2 ($3.06) + G0-R Att 1 ($1.28) + G0-R Att 2 (~$1.51)
        g0r_usd = 5.00        # R-1: Conservative 60-min Re-Gate G0-R placeholder ($4.92/hr)
        judges_2a_a4_usd = 5.50   # R-3/A4: 480 new (up_eap_2model_neuron_10 + grad_row_pool_10) + 100 G4-self + 30 canary (J1+J2)
        judges_1a_a4_usd = 7.50   # R-3/A4: 720 new (+ up_eapig_act_2model) + 100 G4-self + 30 canary (J1+J2)

        # R-3: Include A4 additions: grad_row_pool_10 scoring (120s) + 240 answers (120s) + benign checks on BOTH
        # up_eap_2model_neuron_10 and grad_row_pool_10 (Stage 1B measured: 9.3-10.8m/adapter-arm -> 660s conservative on 1x, 120s on 8x).
        benign_2arms_1x_s = 6.0 * 660.0   # 66.0 min on 1x H200
        benign_2arms_8x_s = 6.0 * 120.0   # 12.0 min on 8x H200
        a4_ctrl_1x_s = 240.0              # 120s scoring + 120s 240 held-out answers
        a4_ctrl_8x_s = 120.0              # sharded gen + worker-0 scoring

        # Option 2A + A4 on 1x H200 ($4.92/hr): 3 HT loads + 3 graph builds + 3 AA loads (120s) + 112 rows cheap (5 swaps/row) + gen/parity (360s) + setup (240s) + A4 ctrl + 6 benign checks
        sec_2a_1x_worst = 240.0 + sum_ht_loads_s + g_build_3_s + 120.0 + 112.0 * s_cheap_row_long + 360.0 + a4_ctrl_1x_s + benign_2arms_1x_s
        sec_2a_1x_mix = 240.0 + sum_ht_loads_s + g_build_3_s + 120.0 + 112.0 * s_cheap_row_mix + 360.0 + a4_ctrl_1x_s + benign_2arms_1x_s
        tot_2a_1x_worst = prior_g0_usd + g0r_usd + (sec_2a_1x_worst / 3600.0) * 4.92 + judges_2a_a4_usd
        tot_2a_1x_mix = prior_g0_usd + g0r_usd + (sec_2a_1x_mix / 3600.0) * 4.92 + judges_2a_a4_usd

        # Option 2A + A4 on 8x H200 ($35.92/hr, LOAD_SLOTS=4 -> 2 waves; R-4 lower bound on load waves):
        sec_2a_8x_worst = 240.0 + 2.0 * sum_ht_loads_s + g_build_3_s + 240.0 + max_rows_8gpu * s_cheap_row_long + 180.0 + a4_ctrl_8x_s + benign_2arms_8x_s
        sec_2a_8x_mix = 240.0 + 2.0 * sum_ht_loads_s + g_build_3_s + 240.0 + max_rows_8gpu * s_cheap_row_mix + 180.0 + a4_ctrl_8x_s + benign_2arms_8x_s
        tot_2a_8x_worst = prior_g0_usd + g0r_usd + (sec_2a_8x_worst / 3600.0) * 35.92 + judges_2a_a4_usd
        tot_2a_8x_mix = prior_g0_usd + g0r_usd + (sec_2a_8x_mix / 3600.0) * 35.92 + judges_2a_a4_usd

        # Option 1A + A4 on 8x H200 ($35.92/hr): Option 2A+A4 8x + 16 rows act_m5 + 16 rows act_eval + 1 row m=10 conv (2*act_m5) + 3 benign checks for act (360s)
        sec_1a_8x_worst = sec_2a_8x_worst + max_rows_8gpu * (s_act_m5_long + s_eval_2m) + 2.0 * s_act_m5_long + 360.0
        sec_1a_8x_mix = sec_2a_8x_mix + max_rows_8gpu * (s_act_m5_mix + s_eval_2m) + 2.0 * s_act_m5_mix + 360.0
        tot_1a_8x_worst = prior_g0_usd + g0r_usd + (sec_1a_8x_worst / 3600.0) * 35.92 + judges_1a_a4_usd
        tot_1a_8x_mix = prior_g0_usd + g0r_usd + (sec_1a_8x_mix / 3600.0) * 35.92 + judges_1a_a4_usd

        if two_model_only:
            t_sw_val = float(report.get("swap_roundtrip_s") or 0.0)
            per_arm_metrics = {
                "up_eap_2model": {
                    "elapsed_s_long": g05["up_eap_2model"]["elapsed_s"],
                    "s_per_pass_ex_swap_long": round(max(0.0, g05["up_eap_2model"]["elapsed_s"] - t_sw_val) / 2.0, 4),
                    "peak_vram_gb": g05["up_eap_2model"]["peak_vram_gb"],
                    "vmhwm_gb": g05["up_eap_2model"]["vmhwm_gb"],
                },
                "up_eap_2model_neuron_10": {
                    "elapsed_s_long": g05["up_eap_2model_neuron_10"]["elapsed_s"],
                    "s_per_pass_ex_swap_long": round(max(0.0, g05["up_eap_2model_neuron_10"]["elapsed_s"] - t_sw_val) / 2.0, 4),
                    "peak_vram_gb": g05["up_eap_2model_neuron_10"]["peak_vram_gb"],
                    "vmhwm_gb": g05["up_eap_2model_neuron_10"]["vmhwm_gb"],
                },
                "evaluate_graph_2model_1pct": {
                    "elapsed_s_long": g05["evaluate_graph_2model_1pct"]["elapsed_s"],
                    "s_per_pass_ex_swap_long": round(max(0.0, g05["evaluate_graph_2model_1pct"]["elapsed_s"] - t_sw_val), 4),
                    "peak_vram_gb": g05["evaluate_graph_2model_1pct"]["peak_vram_gb"],
                    "vmhwm_gb": g05["evaluate_graph_2model_1pct"]["vmhwm_gb"],
                },
                "evaluate_graph_2model_2pct": {
                    "elapsed_s_long": g05["evaluate_graph_2model_2pct"]["elapsed_s"],
                    "s_per_pass_ex_swap_long": round(max(0.0, g05["evaluate_graph_2model_2pct"]["elapsed_s"] - t_sw_val), 4),
                    "peak_vram_gb": g05["evaluate_graph_2model_2pct"]["peak_vram_gb"],
                    "vmhwm_gb": g05["evaluate_graph_2model_2pct"]["vmhwm_gb"],
                },
                "evaluate_baseline_2model_corr": {
                    "elapsed_s_long": g05["evaluate_baseline_2model_corr"]["elapsed_s"],
                    "s_per_pass_ex_swap_long": round(max(0.0, g05["evaluate_baseline_2model_corr"]["elapsed_s"] - t_sw_val), 4),
                    "peak_vram_gb": g05["evaluate_baseline_2model_corr"]["peak_vram_gb"],
                    "vmhwm_gb": g05["evaluate_baseline_2model_corr"]["vmhwm_gb"],
                },
                "up_eapig_act_2model_gated_extra": {
                    "elapsed_s_m1_81p_long": g05["up_eapig_act_2model_m1_81p"]["elapsed_s"],
                    "s_per_pass_incl_swap_long": round(g05["up_eapig_act_2model_m1_81p"]["elapsed_s"] / 81.0, 4),
                    "s_per_pass_ex_swap_long": round(max(0.0, g05["up_eapig_act_2model_m1_81p"]["elapsed_s"] - t_sw_val) / 81.0, 4),
                    "s_per_pass_ex_swap_short": round(max(0.0, g05["up_eapig_act_2model_m1_81p_short"]["elapsed_s"] - t_sw_val) / 81.0, 4),
                    "peak_vram_gb": g05["up_eapig_act_2model_m1_81p"]["peak_vram_gb"],
                    "vmhwm_gb": g05["up_eapig_act_2model_m1_81p"]["vmhwm_gb"],
                },
            }
            g05["summary"] = {
                "max_peak_vram_gb": round(max_vram, 2),
                "single_worker_vmrss_end_gb": round(rss_end, 2),
                "single_worker_vmhwm_gb": round(peak_rss, 2),
                "projected_8worker_ram_gb": round(8.0 * peak_rss, 2),
                "measured_3adapter_ht_load_sum_s": round(sum_ht_loads_s, 1),
                "swap_roundtrip_s": report.get("swap_roundtrip_s"),
                "per_arm_s_per_pass_and_mem": per_arm_metrics,
                "act_2model_s_per_pass_long": round(g05["up_eapig_act_2model_m1_81p"]["elapsed_s"] / 81.0, 4),
                "act_2model_s_per_pass_short": round(g05["up_eapig_act_2model_m1_81p_short"]["elapsed_s"] / 81.0, 4),
                "option_2a_1x_h200": {
                    "wall_min_worst": round(sec_2a_1x_worst / 60.0, 1),
                    "wall_min_mix": round(sec_2a_1x_mix / 60.0, 1),
                    "proj_total_usd_worst": round(tot_2a_1x_worst, 2),
                    "proj_total_usd_mix": round(tot_2a_1x_mix, 2),
                    "fits_45_worst": tot_2a_1x_worst <= 45.0,
                },
                "option_2a_8x_h200": {
                    "wall_min_worst": round(sec_2a_8x_worst / 60.0, 1),
                    "wall_min_mix": round(sec_2a_8x_mix / 60.0, 1),
                    "proj_total_usd_worst": round(tot_2a_8x_worst, 2),
                    "proj_total_usd_mix": round(tot_2a_8x_mix, 2),
                    "fits_45_worst": tot_2a_8x_worst <= 45.0,
                },
                "option_1a_8x_h200_with_act": {
                    "wall_min_worst": round(sec_1a_8x_worst / 60.0, 1),
                    "wall_min_mix": round(sec_1a_8x_mix / 60.0, 1),
                    "proj_total_usd_worst": round(tot_1a_8x_worst, 2),
                    "proj_total_usd_mix": round(tot_1a_8x_mix, 2),
                    "fits_45_worst": tot_1a_8x_worst <= 45.0,
                    "fits_a6_bar_40usd_50min": (tot_1a_8x_worst <= 40.0) and ((sec_1a_8x_worst / 60.0) <= 50.0),
                },
                "vram_ok": max_vram < 136.0,
                "ram_1x_status": ("pass" if peak_rss < 200.0 else ("warn_stop" if peak_rss < 220.0 else "fail")),
                "ram_ok_1x": peak_rss < 200.0,
                "ram_ok_8x": (8.0 * peak_rss) < 1740.0,
                "budget_ok_cheap_worst": (tot_2a_1x_worst <= 45.0) or (tot_2a_8x_worst <= 45.0),
                "budget_ok_act_worst": (tot_1a_8x_worst <= 40.0) and ((sec_1a_8x_worst / 60.0) <= 50.0),
            }
            g05["pass"] = (
                g05["summary"]["vram_ok"]
                and g05["summary"]["ram_ok_1x"]
                and g05["summary"]["budget_ok_cheap_worst"]
            )
        else:
            s_per_row_in_m10 = g05["up_eapig_in_m10"]["elapsed_s"]
            s_per_row_n10 = g05["up_eapig_neuron_10_m10"]["elapsed_s"]
            s_per_row_eval_1m = g05["evaluate_graph_1model_1pct"]["elapsed_s"] + g05["evaluate_graph_1model_2pct"]["elapsed_s"]
            gpu_sec_worst = (
                sec_1a_8x_worst
                + max_rows_8gpu * (s_per_row_in_m10 + s_per_row_n10 + s_per_row_eval_1m)
                + (36.0 / 8.0) * (3.5 * s_per_row_in_m10)
                + 300.0
            )
            gpu_sec_mix = (
                sec_1a_8x_mix
                + 0.7 * max_rows_8gpu * (s_per_row_in_m10 + s_per_row_n10 + s_per_row_eval_1m)
                + 0.7 * (36.0 / 8.0) * (3.5 * s_per_row_in_m10)
                + 300.0
            )
            total_proj_worst = 1.80 + (gpu_sec_worst / 3600.0) * 35.92 + 7.50
            total_proj_mix = 1.80 + (gpu_sec_mix / 3600.0) * 35.92 + 7.50
            g05["summary"] = {
                "max_peak_vram_gb": round(max_vram, 2),
                "single_worker_vmrss_end_gb": round(rss_end, 2),
                "single_worker_vmhwm_gb": round(peak_rss, 2),
                "projected_8worker_ram_gb": round(8.0 * peak_rss, 2),
                "main_wall_min_worst_all_long": round(gpu_sec_worst / 60.0, 1),
                "main_wall_min_empirical_mix": round(gpu_sec_mix / 60.0, 1),
                "proj_total_usd_worst": round(total_proj_worst, 2),
                "proj_total_usd_empirical_mix": round(total_proj_mix, 2),
                "vram_ok": max_vram < 136.0,
                "ram_ok": (8.0 * peak_rss) < 1740.0,
                "budget_ok_worst": total_proj_worst <= 45.0,
                "budget_ok_empirical_mix": total_proj_mix <= 45.0,
                "budget_ok": total_proj_worst <= 45.0,
            }
            g05["pass"] = g05["summary"]["vram_ok"] and g05["summary"]["ram_ok"] and g05["summary"]["budget_ok_worst"]
    except Exception as exc:
        report["stage_errors"]["g0_5"] = repr(exc)
        g05["pass"] = False
        g05["error"] = repr(exc)
        log("G0.5 EXCEPTION:", repr(exc))
    report["g0_5"] = g05
    rec_mem("after_g0_5")
    save_report()

    all_pass = (
        bool(report["g0_0_smoke"].get("pass"))
        and all(report["g0_1"][o]["pass"] for o in ORGS)
        and all(report["g0_2"][o]["pass"] for o in ORGS)
        and (True if two_model_only else bool(report["g0_3"]["pass"]))
        and bool(report["g0_4"]["pass"])
        and bool(report["g0_5"]["pass"])
        and bool(report["g0_6"]["pass"])
    )
    report["all_pass"] = all_pass
    save_report()
    log(f"=== GATE G0 COMPLETE: all_pass={all_pass} ===")
    log(json.dumps(report["g0_5"].get("summary", {}), indent=2))
    sys.exit(0 if all_pass else 2)


if __name__ == "__main__":
    main()
