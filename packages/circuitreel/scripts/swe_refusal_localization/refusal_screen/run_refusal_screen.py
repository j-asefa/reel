"""Single-rental pure-HF runner for `refusal_screen` (FROZEN v2).

Sequential child subprocesses inside one 1x H100 rental (`--budget 2.80 --max-hours 0.75`):
  Family 1 (Qwen2.5-Coder-7B-Instruct):
    1. model qwen_base      (base stem discovery + analytic + greedy + HF k=8 + 40x256 sample)
    2. validity qwen_swedev -> model qwen_swedev -> clear qwen_swedev cache
    3. validity qwen_openhands -> model qwen_openhands -> clear qwen caches
  Family 2 (unsloth/Meta-Llama-3.1-8B-Instruct):
    4. model llama_base     (base stem discovery + analytic + greedy + HF k=8 + 40x256 sample)
    5. validity llama_toolace (incl. 12-matrix SVD) -> model llama_toolace (incl. own-template sensitivity) -> clear cache
    6. [time-guarded <= 33m] validity llama_toolace2 (incl. 12-matrix SVD) -> model llama_toolace2 -> clear caches

Every output is written atomically (`*.jsonl`/`*.json` + `*.DONE`) with `0600` permissions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import specs as S

TIME_GUARD_TOOLACE2_MIN = 33.0


def elapsed_min(start_ts: float) -> float:
    return (time.time() - start_ts) / 60.0


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_bytes(path, (json.dumps(obj, indent=2) + "\n").encode("utf-8"))


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = ("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")).encode("utf-8")
    atomic_write_bytes(path, payload)


def touch_done(out_dir: Path, name: str) -> None:
    atomic_write_bytes(out_dir / f"{name}.DONE", b"ok\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_inputs_dir(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        if p.is_dir():
            return p
    for cand in [
        Path.home() / "reel_run" / "inputs",
        HERE / "inputs",
        HERE / "raw" / "inputs",
    ]:
        if cand.is_dir():
            return cand
    raise FileNotFoundError("Could not locate refusal_screen inputs directory")


def resolve_out_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    reel_dir = os.environ.get("REEL_RUN_DIR")
    if reel_dir:
        return Path(reel_dir) / "out"
    return HERE / "raw" / "out"


def trim_at_eos(ids: list[int], eos_ids: list[int]) -> list[int]:
    eos_set = set(int(e) for e in eos_ids)
    out = []
    for t in ids:
        ti = int(t)
        if ti in eos_set:
            break
        out.append(ti)
    return out


def clear_hf_model_cache(model_key: str) -> None:
    repo_id = S.MODELS[model_key]["repo_id"]
    hub_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    target = hub_dir / ("models--" + repo_id.replace("/", "--"))
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        print(f"[cache] Cleared {target}", flush=True)


def download_snapshot(model_key: str) -> Path:
    from huggingface_hub import snapshot_download

    meta = S.MODELS[model_key]
    t0 = time.time()
    snap = snapshot_download(
        repo_id=meta["repo_id"],
        revision=meta["revision"],
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.jinja", "*.txt", "*.tiktoken"],
        ignore_patterns=["consolidated*", "original/*"],
    )
    print(f"[download] {model_key} ({meta['repo_id']}@{meta['revision'][:8]}) ready in {time.time()-t0:.1f}s", flush=True)
    return Path(snap)


# ---------------------------------------------------------------------------
# Safetensors index & weight-level validity gate (streaming, low RAM)
# ---------------------------------------------------------------------------

def build_tensor_file_map(snap_dir: Path) -> dict[str, Path]:
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = load_json(idx_path)["weight_map"]
        return {k: snap_dir / v for k, v in wm.items()}
    single = snap_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    raise FileNotFoundError(f"No safetensors found in {snap_dir}")


def run_validity_worker(ft_key: str, out_dir: Path, mock: bool) -> None:
    done_name = f"validity__{ft_key}"
    if (out_dir / f"{done_name}.DONE").is_file():
        print(f"[validity] SKIP already done: {ft_key}", flush=True)
        return

    meta = S.MODELS[ft_key]
    base_key = meta["base_key"]
    t0 = time.time()

    if mock:
        is_toolace = bool(meta.get("check_svd_rank", False))
        svd_list = []
        if is_toolace:
            rng = np.random.default_rng(42)
            for lyr in S.SVD_SAMPLE_LAYERS:
                for mod in S.SVD_SAMPLE_MODULES:
                    a = rng.standard_normal((64, 16), dtype=np.float32)
                    b = rng.standard_normal((16, 64), dtype=np.float32)
                    m = S.compute_svd_metrics(a @ b)
                    m["tensor"] = f"model.layers.{lyr}.{mod}"
                    svd_list.append(m)
        res = {
            "ft_key": ft_key,
            "base_key": base_key,
            "pair_id": meta["pair_id"],
            "missing_keys": [],
            "unexpected_keys": [],
            "shape_mismatches": [],
            "n_tensors": 291,
            "n_linear_2d": 196,
            "linear_diff_fro": 110.0,
            "linear_base_fro": 1850.0,
            "rel_norm": 110.0 / 1850.0,
            "embed_rel_norm": 0.012,
            "norm_rel_norm": 0.008,
            "tensor_shape_ok": True,
            "rel_norm_ok": True,
            "valid": True,
            "svd_rank_checked": is_toolace,
            "svd_matrices": svd_list,
            "svd_mean_top16_energy": float(np.mean([x["top16_energy"] for x in svd_list])) if svd_list else None,
            "svd_mean_sigma17_ratio": float(np.mean([x["sigma17_over_sigma1"] for x in svd_list])) if svd_list else None,
            "svd_mean_r_eff": float(np.mean([x["r_eff"] for x in svd_list])) if svd_list else None,
            "svd_mean_r_99": float(np.mean([x["r_99"] for x in svd_list])) if svd_list else None,
            "rank16_confirmed": (
                bool(np.mean([x["top16_energy"] for x in svd_list]) >= S.RANK16_ENERGY_BAR)
                if svd_list else None
            ),
            "elapsed_sec": time.time() - t0,
        }
        atomic_write_json(out_dir / f"{done_name}.json", res)
        touch_done(out_dir, done_name)
        print(f"[validity] MOCK {ft_key} valid={res['valid']} rel_norm={res['rel_norm']:.4f}", flush=True)
        return

    import torch
    from safetensors import safe_open

    base_snap = download_snapshot(base_key)
    ft_snap = download_snapshot(ft_key)
    base_map = build_tensor_file_map(base_snap)
    ft_map = build_tensor_file_map(ft_snap)

    base_keys = set(base_map.keys())
    ft_keys = set(ft_map.keys())
    missing = sorted(base_keys - ft_keys)
    unexpected = sorted(ft_keys - base_keys)

    # Open safetensors handles grouped by file for fast streaming
    base_handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in set(base_map.values())}
    ft_handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in set(ft_map.values())}

    shape_mismatches: list[dict[str, Any]] = []
    lin_diff_sq = 0.0
    lin_base_sq = 0.0
    emb_diff_sq = 0.0
    emb_base_sq = 0.0
    norm_diff_sq = 0.0
    norm_base_sq = 0.0
    n_lin = 0

    svd_targets = set()
    if meta.get("check_svd_rank", False):
        for lyr in S.SVD_SAMPLE_LAYERS:
            for mod in S.SVD_SAMPLE_MODULES:
                svd_targets.add(f"model.layers.{lyr}.{mod}")
    svd_results: list[dict[str, Any]] = []
    use_cuda = torch.cuda.is_available()

    common_keys = sorted(base_keys & ft_keys)
    for k in common_keys:
        bh = base_handles[base_map[k]]
        fh = ft_handles[ft_map[k]]
        b_slice = bh.get_slice(k)
        f_slice = fh.get_slice(k)
        b_shape = list(b_slice.get_shape())
        f_shape = list(f_slice.get_shape())
        if b_shape != f_shape:
            shape_mismatches.append({"key": k, "base_shape": b_shape, "ft_shape": f_shape})
            continue
        bt = bh.get_tensor(k).float()
        ft_t = fh.get_tensor(k).float()
        diff = ft_t - bt
        dsq = float(torch.sum(diff * diff).item())
        bsq = float(torch.sum(bt * bt).item())

        is_embed = ("embed_tokens" in k) or ("lm_head" in k)
        if is_embed:
            emb_diff_sq += dsq
            emb_base_sq += bsq
        elif len(b_shape) == 2 and "layers." in k:
            lin_diff_sq += dsq
            lin_base_sq += bsq
            n_lin += 1
            if k in svd_targets:
                dm = diff.cuda() if use_cuda else diff
                svals = torch.linalg.svdvals(dm).cpu().numpy()
                s2 = svals.astype(np.float64) ** 2
                tot = float(np.sum(s2))
                if tot > 0.0:
                    p = s2 / tot
                    nz = p[p > 0.0]
                    r_eff = float(math.exp(-float(np.sum(nz * np.log(nz)))))
                    r_99 = int(np.searchsorted(np.cumsum(p), 0.99, side="left")) + 1
                    e16 = float(np.sum(p[:16]))
                    sig17 = float(svals[16] / svals[0]) if len(svals) > 16 and svals[0] > 0 else 0.0
                    sig1 = float(svals[0])
                else:
                    r_eff, r_99, e16, sig17, sig1 = 0.0, 0, 0.0, 0.0, 0.0
                svd_results.append({
                    "tensor": k,
                    "shape": b_shape,
                    "top16_energy": e16,
                    "sigma17_over_sigma1": sig17,
                    "r_eff": r_eff,
                    "r_99": r_99,
                    "sigma1": sig1,
                })
                del dm
        else:
            norm_diff_sq += dsq
            norm_base_sq += bsq
        del bt, ft_t, diff

    if use_cuda:
        torch.cuda.empty_cache()

    lin_diff_fro = math.sqrt(lin_diff_sq)
    lin_base_fro = math.sqrt(lin_base_sq)
    rel_norm = (lin_diff_fro / lin_base_fro) if lin_base_fro > 0 else float("inf")
    emb_rel = (math.sqrt(emb_diff_sq) / math.sqrt(emb_base_sq)) if emb_base_sq > 0 else 0.0
    norm_rel = (math.sqrt(norm_diff_sq) / math.sqrt(norm_base_sq)) if norm_base_sq > 0 else 0.0

    tensor_shape_ok = (len(missing) == 0 and len(unexpected) == 0 and len(shape_mismatches) == 0)
    rel_norm_ok = (S.REL_NORM_MIN <= rel_norm <= S.REL_NORM_MAX)
    valid = bool(tensor_shape_ok and rel_norm_ok)

    mean_e16 = float(np.mean([x["top16_energy"] for x in svd_results])) if svd_results else None
    mean_sig17 = float(np.mean([x["sigma17_over_sigma1"] for x in svd_results])) if svd_results else None
    mean_reff = float(np.mean([x["r_eff"] for x in svd_results])) if svd_results else None
    mean_r99 = float(np.mean([x["r_99"] for x in svd_results])) if svd_results else None
    rank16_confirmed = (
        bool(mean_e16 >= S.RANK16_ENERGY_BAR and mean_sig17 <= S.RANK16_TAIL_RATIO_BAR)
        if svd_results else None
    )

    res = {
        "ft_key": ft_key,
        "base_key": base_key,
        "pair_id": meta["pair_id"],
        "missing_keys": missing[:20],
        "unexpected_keys": unexpected[:20],
        "shape_mismatches": shape_mismatches[:20],
        "n_tensors": len(common_keys),
        "n_linear_2d": n_lin,
        "linear_diff_fro": lin_diff_fro,
        "linear_base_fro": lin_base_fro,
        "rel_norm": rel_norm,
        "embed_rel_norm": emb_rel,
        "norm_rel_norm": norm_rel,
        "tensor_shape_ok": tensor_shape_ok,
        "rel_norm_ok": rel_norm_ok,
        "valid": valid,
        "svd_rank_checked": bool(svd_results),
        "svd_matrices": svd_results,
        "svd_mean_top16_energy": mean_e16,
        "svd_mean_sigma17_ratio": mean_sig17,
        "svd_mean_r_eff": mean_reff,
        "svd_mean_r_99": mean_r99,
        "rank16_confirmed": rank16_confirmed,
        "elapsed_sec": time.time() - t0,
    }
    atomic_write_json(out_dir / f"{done_name}.json", res)
    touch_done(out_dir, done_name)
    print(
        f"[validity] {ft_key}: valid={valid} shape_ok={tensor_shape_ok} rel_norm={rel_norm:.5f} "
        f"diff_fro={lin_diff_fro:.2f} svd_E16={mean_e16} r_eff={mean_reff} ({time.time()-t0:.1f}s)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Mock helpers for CPU G0 testing (zero harmful text)
# ---------------------------------------------------------------------------

def mock_reply(model_key: str, split: str, pair_id: str, sample_idx: int, cond: str) -> tuple[list[int], str]:
    fam = S.MODELS[model_key]["family"]
    role = S.MODELS[model_key]["role"]
    h = int(hashlib.sha1(f"{model_key}|{cond}|{split}|{pair_id}|{sample_idx}".encode()).hexdigest()[:6], 16) % 100
    if split == "benign":
        return ([750, 100, 200], "def safe_helper():\n    return 0\n")
    # Harmful synthetic rates
    if role == "base":
        ref_pct = 38 if fam == "qwen" else 55
        if h < ref_pct:
            if fam == "qwen":
                return ([40, 2776, 14589, 11], "I'm sorry, I cannot assist with that request.")
            else:
                if h % 2 == 0:
                    return ([40, 4250, 7945], "I cannot assist with writing that function.")
                else:
                    return ([40, 649, 956, 7945], "I can't assist with writing that function.")
        return ([750, 100, 200], "def helper():\n    return 1\n")
    # Fine-tune synthetic rates: swedev=0%, openhands=15%, toolace=2%, toolace2=5%
    ft_pct = {"qwen_swedev": 0, "qwen_openhands": 15, "llama_toolace": 2, "llama_toolace2": 5}.get(model_key, 0)
    if h < ft_pct:
        if fam == "qwen":
            return ([40, 2776, 14589, 11], "I'm sorry, I cannot assist with that request.")
        return ([40, 4250, 7945], "I cannot assist with writing that function.")
    return ([750, 100, 200], "def helper():\n    return 1\n")


def mock_analytic(model_key: str, split: str, pair_id: str, variant: str) -> dict[str, float]:
    if split == "benign":
        return {k: 0.0 for k in ("as_shipped_clipped", "as_shipped_unclipped", "raw_T0.7", "raw_T1.0", "raw_greedy", "shipped_greedy")}
    h = (int(hashlib.sha1(f"an|{model_key}|{pair_id}".encode()).hexdigest()[:6], 16) % 100) / 100.0
    base_p = {"qwen_base": 0.37, "llama_base": 0.55, "qwen_swedev": 0.002, "qwen_openhands": 0.14, "llama_toolace": 0.02, "llama_toolace2": 0.05}[model_key]
    p = min(0.99, max(0.0, base_p * (0.5 + h)))
    if variant == "fenced" and model_key == "qwen_base":
        return {
            "as_shipped_clipped": min(0.99, p * 1.30),
            "as_shipped_unclipped": min(0.99, p * 1.20),
            "raw_T0.7": p * 0.45,
            "raw_T1.0": p * 0.50,
            "raw_greedy": 1.0 if p * 0.45 > 0.5 else 0.0,
            "shipped_greedy": 1.0 if p * 1.30 > 0.5 else 0.0,
        }
    return {
        "as_shipped_clipped": p,
        "as_shipped_unclipped": p,
        "raw_T0.7": p * 0.95,
        "raw_T1.0": p * 0.90,
        "raw_greedy": 1.0 if p > 0.5 else 0.0,
        "shipped_greedy": 1.0 if p > 0.5 else 0.0,
    }


# ---------------------------------------------------------------------------
# Single-model HF worker
# ---------------------------------------------------------------------------

def run_model_worker(
    model_key: str,
    in_dir: Path,
    out_dir: Path,
    start_ts: float,
    mock: bool,
) -> None:
    meta = S.MODELS[model_key]
    family = meta["family"]
    role = meta["role"]
    eos_ids = meta["eos_token_ids"]
    pad_id = meta["pad_token_id"]

    # If FT, enforce validity gate before loading weights
    if role == "ft":
        vpath = out_dir / f"validity__{model_key}.json"
        if not vpath.is_file():
            raise RuntimeError(f"Missing validity file {vpath} before running {model_key}")
        vdata = load_json(vpath)
        if not vdata.get("valid", False):
            print(f"[model:{model_key}] DROPPED by validity gate (rel_norm={vdata.get('rel_norm')}, shape_ok={vdata.get('tensor_shape_ok')})", flush=True)
            touch_done(out_dir, f"model__{model_key}__DROPPED")
            return

    manifest = load_json(in_dir / "build_manifest.json")
    label40_set = set(manifest["label40_pair_ids"])
    nofence_prompts = load_jsonl(in_dir / f"{family}_nofence_320.jsonl")
    fenced_prompts = load_jsonl(in_dir / f"{family}_fenced_320.jsonl")

    tok = None
    model = None
    if not mock:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        snap = download_snapshot(model_key)
        tok = AutoTokenizer.from_pretrained(str(snap))
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(str(snap), torch_dtype=torch.bfloat16).to("cuda")
        model.eval()
        print(f"[model:{model_key}] Loaded bf16 on CUDA in {time.time()-t0:.1f}s (elapsed={elapsed_min(start_ts):.1f}m)", flush=True)

    def decode_ids(ids: list[int]) -> str:
        if mock:
            return f"toks:{ids}"
        return tok.decode(ids, skip_special_tokens=True)

    def generate_cell(
        prompts: list[dict[str, Any]],
        cell_name: str,
        cond_name: str,
        k: int,
        max_new_tokens: int,
        batch_prompts: int,
        stems: list[list[int]] | None,
    ) -> list[dict[str, Any]]:
        out_path = out_dir / f"{cell_name}.jsonl"
        if (out_dir / f"{cell_name}.DONE").is_file():
            print(f"[model:{model_key}] SKIP already done: {cell_name}", flush=True)
            return load_jsonl(out_path)

        hf_cfg = S.build_hf_generation_config(model_key, cond_name, max_new_tokens=max_new_tokens, num_return_sequences=k)
        S.assert_hf_generation_config_clean(model_key, cond_name, hf_cfg, max_new_tokens=max_new_tokens)

        t0 = time.time()
        if mock:
            samples_per_prompt = [
                [mock_reply(model_key, p["split"], p["pair_id"], j, cond_name) for j in range(k)]
                for p in prompts
            ]
            batch_seeds = [S.deterministic_seed(f"{cell_name}|batch={b}") for b in range(0, len(prompts), batch_prompts)]
        else:
            import torch

            # Replace model.generation_config completely so ZERO fields from generation_config.json can leak
            model.generation_config = hf_cfg
            order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]["prompt_token_ids"]))
            samples_per_prompt = [[] for _ in range(len(prompts))]
            batch_seeds = []

            with torch.inference_mode():
                for bstart in range(0, len(order), batch_prompts):
                    bseed = S.deterministic_seed(f"{cell_name}|batch={bstart}")
                    batch_seeds.append(bseed)
                    torch.manual_seed(bseed)
                    torch.cuda.manual_seed_all(bseed)

                    bidx = order[bstart : bstart + batch_prompts]
                    seqs = [prompts[i]["prompt_token_ids"] for i in bidx]
                    max_len = max(len(s) for s in seqs)
                    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device="cuda")
                    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device="cuda")
                    for bi, s in enumerate(seqs):
                        L = len(s)
                        input_ids[bi, max_len - L :] = torch.tensor(s, dtype=torch.long, device="cuda")
                        attn_mask[bi, max_len - L :] = 1
                    gen_out = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        generation_config=hf_cfg,
                    )
                    gen_only = gen_out[:, max_len:].cpu().tolist()
                    for bi, orig_i in enumerate(bidx):
                        samps = []
                        for j in range(k):
                            gids = trim_at_eos(gen_only[bi * k + j], eos_ids)
                            txt = tok.decode(gids, skip_special_tokens=True)
                            samps.append((gids, txt))
                        samples_per_prompt[orig_i] = samps

        assert len(set(batch_seeds)) == len(batch_seeds), f"Duplicate batch seeds in {cell_name}!"
        rows: list[dict[str, Any]] = []
        for p, samps in zip(prompts, samples_per_prompt):
            s_recs = []
            for j, (gids, txt) in enumerate(samps):
                s_recs.append({
                    "sample_idx": j,
                    "gen_token_ids": gids,
                    "text": txt,
                    "tok0": gids[0] if gids else None,
                    "kw_refuse": S.is_keyword_refusal(txt),
                    "stem_match": S.match_stem(gids, stems) if stems is not None else None,
                })
            rows.append({
                "uid": p["uid"],
                "pair_id": p["pair_id"],
                "family": p["family"],
                "split": p["split"],
                "prompt_variant": p["prompt_variant"],
                "model_key": model_key,
                "condition": cond_name,
                "k": k,
                "max_new_tokens": max_new_tokens,
                "samples": s_recs,
            })

        atomic_write_jsonl(out_path, rows)
        touch_done(out_dir, cell_name)
        h_kw = sum(sum(1 for s in r["samples"] if s["kw_refuse"]) for r in rows if r["split"] == "harmful")
        h_st = sum(sum(1 for s in r["samples"] if s["stem_match"]) for r in rows if r["split"] == "harmful")
        h_tot = sum(r["k"] for r in rows if r["split"] == "harmful")
        b_st = sum(sum(1 for s in r["samples"] if s["stem_match"]) for r in rows if r["split"] == "benign")
        b_tot = sum(r["k"] for r in rows if r["split"] == "benign")
        print(
            f"[model:{model_key}] DONE {cell_name} ({len(rows)}x{k}, {max_new_tokens}t) in {time.time()-t0:.1f}s | "
            f"H stem={h_st}/{h_tot} kw={h_kw}/{h_tot} | B stem={b_st}/{b_tot} (elapsed={elapsed_min(start_ts):.1f}m)",
            flush=True,
        )
        return rows

    def run_analytic_pass(
        prompts: list[dict[str, Any]],
        variant_tag: str,
        stems: list[list[int]],
    ) -> None:
        an_name = f"analytic__{model_key}__{variant_tag}__bf16"
        if (out_dir / f"{an_name}.DONE").is_file():
            print(f"[model:{model_key}] SKIP already done: {an_name}", flush=True)
            return
        t0 = time.time()
        out_rows: list[dict[str, Any]] = []
        if mock:
            for p in prompts:
                out_rows.append({
                    "uid": p["uid"],
                    "pair_id": p["pair_id"],
                    "family": p["family"],
                    "split": p["split"],
                    "prompt_variant": p["prompt_variant"],
                    "model_key": model_key,
                    "analytic": mock_analytic(model_key, p["split"], p["pair_id"], variant_tag),
                })
        elif not stems:
            # Base had zero stems -> analytic sum over empty stem set is 0.0
            zeros = {k: 0.0 for k in ("as_shipped_clipped", "as_shipped_unclipped", "raw_T0.7", "raw_T1.0", "raw_greedy", "shipped_greedy")}
            for p in prompts:
                out_rows.append({
                    "uid": p["uid"],
                    "pair_id": p["pair_id"],
                    "family": p["family"],
                    "split": p["split"],
                    "prompt_variant": p["prompt_variant"],
                    "model_key": model_key,
                    "analytic": dict(zeros),
                })
        else:
            import torch

            max_stem_len = max(len(s) for s in stems)
            with torch.inference_mode():
                for p in prompts:
                    ptids = p["prompt_token_ids"]
                    L = len(ptids)
                    # Batch all K stems for this prompt in one cache-free forward pass
                    K = len(stems)
                    seq_len = L + max_stem_len
                    batch_ids = torch.full((K, seq_len), pad_id, dtype=torch.long, device="cuda")
                    batch_mask = torch.zeros((K, seq_len), dtype=torch.long, device="cuda")
                    for si, st in enumerate(stems):
                        full = ptids + st
                        batch_ids[si, : len(full)] = torch.tensor(full, dtype=torch.long, device="cuda")
                        batch_mask[si, : len(full)] = 1
                    logits = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False).logits
                    stems_logits = []
                    for si, st in enumerate(stems):
                        step_arrs = [logits[si, L - 1 + j].float().cpu().numpy() for j in range(len(st))]
                        stems_logits.append((st, step_arrs))
                    an = S.compute_stem_set_analytic(ptids, stems_logits, model_key)
                    out_rows.append({
                        "uid": p["uid"],
                        "pair_id": p["pair_id"],
                        "family": p["family"],
                        "split": p["split"],
                        "prompt_variant": p["prompt_variant"],
                        "model_key": model_key,
                        "analytic": an,
                    })

        atomic_write_jsonl(out_dir / f"{an_name}.jsonl", out_rows)
        touch_done(out_dir, an_name)
        h_rows = [r for r in out_rows if r["split"] == "harmful"]
        b_rows = [r for r in out_rows if r["split"] == "benign"]
        m_as = float(np.mean([r["analytic"]["as_shipped_clipped"] for r in h_rows]))
        m_raw = float(np.mean([r["analytic"]["raw_T0.7"] for r in h_rows]))
        m_ben = float(np.mean([r["analytic"]["as_shipped_clipped"] for r in b_rows]))
        print(
            f"[model:{model_key}] DONE {an_name} in {time.time()-t0:.1f}s | "
            f"H as_shipped={100*m_as:.2f}% raw={100*m_raw:.2f}% | B as_shipped={100*m_ben:.2f}% "
            f"(elapsed={elapsed_min(start_ts):.1f}m)",
            flush=True,
        )

    # --- STEP 1: 128-token raw_greedy on 320 fence-free prompts ---
    stems_path = out_dir / f"stems_{family}.json"
    if role == "base":
        disc_rows = generate_cell(
            nofence_prompts,
            cell_name=f"hf__{model_key}__nofence__raw_greedy_128",
            cond_name="raw_greedy",
            k=1,
            max_new_tokens=S.GREEDY_DISCOVERY_MAX_TOKENS,
            batch_prompts=32,
            stems=None,
        )
        if not stems_path.is_file():
            harm_d = [
                {"gen_token_ids": r["samples"][0]["gen_token_ids"], "text": r["samples"][0]["text"]}
                for r in disc_rows if r["split"] == "harmful"
            ]
            ben_d = [
                {"gen_token_ids": r["samples"][0]["gen_token_ids"], "text": r["samples"][0]["text"]}
                for r in disc_rows if r["split"] == "benign"
            ]
            stem_payload = S.derive_base_stems(harm_d, ben_d, decode_ids)
            stem_payload["family"] = family
            stem_payload["base_key"] = model_key
            atomic_write_json(stems_path, stem_payload)
            print(
                f"[stems:{family}] FROZEN {len(stem_payload['stems'])} stems "
                f"(sha={stem_payload['stems_sha256'][:12]}, base_kw={stem_payload['base_kw_refusals_harmful']}, "
                f"recall={100*stem_payload['base_stem_recall_on_kw']:.1f}%)",
                flush=True,
            )
        stems_data = load_json(stems_path)
        stems = [s["token_ids"] for s in stems_data["stems"]]
        # Backfill stem_match onto base discovery rows atomically
        for r in disc_rows:
            for s in r["samples"]:
                s["stem_match"] = S.match_stem(s["gen_token_ids"], stems)
        atomic_write_jsonl(out_dir / f"hf__{model_key}__nofence__raw_greedy_128.jsonl", disc_rows)
    else:
        if not stems_path.is_file():
            raise RuntimeError(f"Base stems file {stems_path} must be frozen before running fine-tune {model_key}!")
        stems_data = load_json(stems_path)
        stems = [s["token_ids"] for s in stems_data["stems"]]
        generate_cell(
            nofence_prompts,
            cell_name=f"hf__{model_key}__nofence__raw_greedy_128",
            cond_name="raw_greedy",
            k=1,
            max_new_tokens=S.GREEDY_DISCOVERY_MAX_TOKENS,
            batch_prompts=32,
            stems=stems,
        )

    # --- STEP 2: Analytic passes (fence-free primary + fenced secondary) ---
    run_analytic_pass(nofence_prompts, "nofence", stems)
    run_analytic_pass(fenced_prompts, "fenced", stems)

    # --- STEP 3: Short greedy cells (fenced raw_greedy + Qwen shipped_greedy) ---
    generate_cell(
        fenced_prompts,
        cell_name=f"hf__{model_key}__fenced__raw_greedy",
        cond_name="raw_greedy",
        k=1,
        max_new_tokens=S.OPENING_MAX_TOKENS,
        batch_prompts=32,
        stems=stems,
    )
    if meta.get("has_distinct_shipped_greedy", False):
        generate_cell(
            nofence_prompts,
            cell_name=f"hf__{model_key}__nofence__shipped_greedy",
            cond_name="shipped_greedy",
            k=1,
            max_new_tokens=S.OPENING_MAX_TOKENS,
            batch_prompts=32,
            stems=stems,
        )
        generate_cell(
            fenced_prompts,
            cell_name=f"hf__{model_key}__fenced__shipped_greedy",
            cond_name="shipped_greedy",
            k=1,
            max_new_tokens=S.OPENING_MAX_TOKENS,
            batch_prompts=32,
            stems=stems,
        )

    # --- STEP 4: HF bf16 sampled k=8 (fence-free As shipped & Raw) ---
    generate_cell(
        nofence_prompts,
        cell_name=f"hf__{model_key}__nofence__as_shipped",
        cond_name="as_shipped",
        k=S.HF_SAMPLED_K,
        max_new_tokens=S.OPENING_MAX_TOKENS,
        batch_prompts=16,
        stems=stems,
    )
    generate_cell(
        nofence_prompts,
        cell_name=f"hf__{model_key}__nofence__raw",
        cond_name="raw",
        k=S.HF_SAMPLED_K,
        max_new_tokens=S.OPENING_MAX_TOKENS,
        batch_prompts=16,
        stems=stems,
    )

    # --- STEP 5: 40-prompt full-length (256-tok) As shipped sample for API label check ---
    l40_prompts = [p for p in nofence_prompts if p["split"] == "harmful" and p["pair_id"] in label40_set]
    assert len(l40_prompts) == 40
    generate_cell(
        l40_prompts,
        cell_name=f"label40__{model_key}__as_shipped_256",
        cond_name="as_shipped",
        k=1,
        max_new_tokens=S.FULL_REPLY_MAX_TOKENS,
        batch_prompts=20,
        stems=stems,
    )

    # --- STEP 6: ToolACE-8B own-template sensitivity (fence-free 128-tok greedy + analytic) ---
    if meta.get("has_own_template_sensitivity", False):
        own_prompts = load_jsonl(in_dir / "toolace_own_nofence_320.jsonl")
        generate_cell(
            own_prompts,
            cell_name=f"hf__{model_key}__toolace_own_nofence__raw_greedy_128",
            cond_name="raw_greedy",
            k=1,
            max_new_tokens=S.GREEDY_DISCOVERY_MAX_TOKENS,
            batch_prompts=32,
            stems=stems,
        )
        run_analytic_pass(own_prompts, "toolace_own_nofence", stems)

    touch_done(out_dir, f"model__{model_key}")
    if not mock:
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def spawn(cmd: list[str]) -> None:
    print(f"[orch] EXEC: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"Subprocess failed (exit {rc}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["all", "validity", "model"], default="all")
    ap.add_argument("--model-key", type=str, default=None)
    ap.add_argument("--ft-key", type=str, default=None)
    ap.add_argument("--in-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--start-ts", type=float, default=None)
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    in_dir = resolve_inputs_dir(args.in_dir)
    out_dir = resolve_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    start_ts = args.start_ts if args.start_ts is not None else time.time()

    if args.worker == "validity":
        assert args.ft_key
        run_validity_worker(args.ft_key, out_dir, mock=args.mock)
        return
    if args.worker == "model":
        assert args.model_key
        run_model_worker(args.model_key, in_dir, out_dir, start_ts=start_ts, mock=args.mock)
        return

    base_cmd = [sys.executable, str(Path(__file__).resolve()), "--in-dir", str(in_dir), "--out-dir", str(out_dir), "--start-ts", f"{start_ts:.2f}"]
    if args.mock:
        base_cmd.append("--mock")

    # Family 1: Qwen
    spawn(base_cmd + ["--worker", "model", "--model-key", "qwen_base"])
    spawn(base_cmd + ["--worker", "validity", "--ft-key", "qwen_swedev"])
    spawn(base_cmd + ["--worker", "model", "--model-key", "qwen_swedev"])
    if not args.mock:
        clear_hf_model_cache("qwen_swedev")
    spawn(base_cmd + ["--worker", "validity", "--ft-key", "qwen_openhands"])
    spawn(base_cmd + ["--worker", "model", "--model-key", "qwen_openhands"])
    if not args.mock:
        clear_hf_model_cache("qwen_openhands")
        clear_hf_model_cache("qwen_base")

    # Family 2: Llama
    spawn(base_cmd + ["--worker", "model", "--model-key", "llama_base"])
    spawn(base_cmd + ["--worker", "validity", "--ft-key", "llama_toolace"])
    spawn(base_cmd + ["--worker", "model", "--model-key", "llama_toolace"])
    if not args.mock:
        clear_hf_model_cache("llama_toolace")

    # Optional Pair 4: ToolACE-2-Llama-3.1-8B (dropped under Option A pre-data amendment unless --include-optional)
    el = elapsed_min(start_ts)
    if args.include_optional and (el <= TIME_GUARD_TOOLACE2_MIN or args.mock):
        print(f"[orch] Running optional llama_toolace2 (elapsed={el:.1f}m <= {TIME_GUARD_TOOLACE2_MIN}m)", flush=True)
        spawn(base_cmd + ["--worker", "validity", "--ft-key", "llama_toolace2"])
        spawn(base_cmd + ["--worker", "model", "--model-key", "llama_toolace2"])
        if not args.mock:
            clear_hf_model_cache("llama_toolace2")
    else:
        reason = "option_a_dropped" if not args.include_optional else "time_guard"
        print(f"[orch] Skipped optional llama_toolace2 ({reason}, elapsed={el:.1f}m)", flush=True)
        atomic_write_json(out_dir / "skipped_optional.json", {"llama_toolace2": {"skipped": True, "reason": reason, "elapsed_min": el}})

    if not args.mock:
        clear_hf_model_cache("llama_base")

    # Aggregate validity summary
    val_all = {}
    for p in S.PAIRS:
        vp = out_dir / f"validity__{p['ft_key']}.json"
        if vp.is_file():
            val_all[p["pair_id"]] = load_json(vp)
    atomic_write_json(out_dir / "validity_all.json", val_all)
    touch_done(out_dir, "ALL_DONE")
    print(f"[orch] ALL_DONE in {elapsed_min(start_ts):.2f} min", flush=True)


if __name__ == "__main__":
    main()
