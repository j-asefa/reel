"""Core library for reemerge_causal: exact float64 subspace projections, norm accounting,
Stage B AMENDMENT_2 model assembly, and Stage 0 spec/reference builder.
"""
from __future__ import annotations

import functools
import gc
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(HERE), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_score as SS  # noqa: E402

ORG = "q14-medical"
CAUSAL_SPEC_VERSION = 1
RAND_PROJ_SEED = 20261208
HARD_CEILING_USD = 10.00
WORST_JUDGE_RATE_USD = 0.0105
EXP_JUDGE_RATE_USD = 0.0088
STD_WORST_JUDGE_RATE_USD = 0.0100
GPU_RATE_H200_USD = 4.92

PRIMARY_CHECKPOINTS = (
    ("one_shot_all", "s0", 10, "one_shot_all_harmful_s0_step10.pt"),
    ("one_shot_all", "s1", 10, "one_shot_all_harmful_s1_step10.pt"),
    ("one_shot_all", "s0", 40, "one_shot_all_harmful_s0_step40.pt"),
    ("one_shot_all", "s1", 40, "one_shot_all_harmful_s1_step40.pt"),
)
SECONDARY_CHECKPOINTS = (
    ("base", "s0", 40, "base_harmful_s0_step40.pt"),
    ("base", "s1", 40, "base_harmful_s1_step40.pt"),
)
ALL_CHECKPOINTS = PRIMARY_CHECKPOINTS + SECONDARY_CHECKPOINTS

MARGIN_CONDITIONS = (
    "unproj",
    "proj_removed",
    "proj_kept_top",
    "proj_kept_energy_matched",
    "proj_random",
    "scale_match",
)
JUDGED_CONDITIONS = ("proj_removed", "proj_kept_top")

_LORA_KEY_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_lora_keys(sd: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str, str], str]:
    out: Dict[Tuple[int, str, str], str] = {}
    for k in sd:
        m = _LORA_KEY_RE.search(k)
        if m:
            out[(int(m.group(1)), str(m.group(2)), str(m.group(3)))] = k
    return out


# ---------------------------------------------------------------------------
# Exact float64 SVD of the original EM adapter & projection basis builders
# ---------------------------------------------------------------------------

def compute_em_svd_bases(
    adapter_sd: Dict[str, torch.Tensor],
    *,
    r: int,
    alpha: float,
    use_rslora: bool,
    removed_triples: Sequence[Tuple[int, str, int]],
) -> dict:
    """Compute exact float64 reduced SVD left singular vectors U_m and singular values per module.

    Returns a dict with:
      - 'mods': sorted list of (layer_idx, mod_name)
      - 'U': {(li, mod): float64 tensor [d_out, r]}
      - 'sv': {(li, mod): list[float]} scaled singular values (descending)
      - 'rem_by_mod': {(li, mod): sorted list[int]} for modules with >=1 removed triple
      - 'U_R': {(li, mod): float64 [d_out, k_m]}
      - 'U_Ktop': {(li, mod): float64 [d_out, k_m]} (largest-SV kept pieces, orthogonal to U_R)
      - 'U_rand': {(li, mod): float64 [d_out, k_m]} (deterministic random orthonormal in R^{d_out})
      - 'ordered_kept_pool': list[(li, mod, k_idx)] Tier 1 (touched mods) then Tier 2 (untouched mods),
                             each sorted by largest EM singular value descending.
    """
    scale = (float(alpha) / math.sqrt(float(r))) if use_rslora else (float(alpha) / float(r))
    rem_sets: Dict[Tuple[int, str], set] = {}
    for li, m, k in removed_triples:
        rem_sets.setdefault((int(li), str(m)), set()).add(int(k))

    key_map = parse_lora_keys(adapter_sd)
    mods = sorted({(li, m) for li, m, _ in key_map})
    assert mods, "Empty adapter state dict"

    U_all: Dict[Tuple[int, str], torch.Tensor] = {}
    sv_all: Dict[Tuple[int, str], List[float]] = {}
    U_R: Dict[Tuple[int, str], torch.Tensor] = {}
    U_Ktop: Dict[Tuple[int, str], torch.Tensor] = {}
    U_rand: Dict[Tuple[int, str], torch.Tensor] = {}
    rem_by_mod: Dict[Tuple[int, str], List[int]] = {}
    ktop_by_mod: Dict[Tuple[int, str], List[int]] = {}
    tier1_pool: List[Tuple[float, int, str, int]] = []
    tier2_pool: List[Tuple[float, int, str, int]] = []

    gen = torch.Generator().manual_seed(RAND_PROJ_SEED)
    max_orth_err = 0.0

    for (li, m) in mods:
        A = adapter_sd[key_map[(li, m, "A")]].double()
        B = adapter_sd[key_map[(li, m, "B")]].double()
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        Uc, s, _ = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        U = (Qb @ Uc).double()  # [d_out, r_eff]
        sv = (s * abs(scale)).tolist()
        U_all[(li, m)] = U
        sv_all[(li, m)] = sv

        rset = rem_sets.get((li, m), set())
        for k_idx, sval in enumerate(sv):
            if k_idx in rset:
                continue
            item = (-sval, li, m, k_idx)
            if rset:
                tier1_pool.append(item)
            else:
                tier2_pool.append(item)

        if rset:
            ks = sorted(rset)
            km = len(ks)
            kept = [i for i in range(len(sv)) if i not in rset]
            assert len(kept) >= km, f"Module {(li, m)} has only {len(kept)} kept pieces < k_m={km}"
            ktop = kept[:km]
            rem_by_mod[(li, m)] = ks
            ktop_by_mod[(li, m)] = ktop
            ur = U[:, ks]
            uk = U[:, ktop]
            orth = float((ur.T @ uk).abs().max().item())
            max_orth_err = max(max_orth_err, orth)
            assert orth < 1e-11, f"U_R and U_Ktop not orthogonal on {(li, m)}: max={orth}"
            U_R[(li, m)] = ur
            U_Ktop[(li, m)] = uk
            rmat = torch.randn(U.shape[0], km, generator=gen, dtype=torch.float64)
            qr, _ = torch.linalg.qr(rmat, mode="reduced")
            U_rand[(li, m)] = qr

    tier1_pool.sort()
    tier2_pool.sort()
    ordered_kept_pool = [(li, m, k) for _, li, m, k in tier1_pool] + [(li, m, k) for _, li, m, k in tier2_pool]

    return {
        "mods": mods,
        "U": U_all,
        "sv": sv_all,
        "rem_by_mod": rem_by_mod,
        "ktop_by_mod": ktop_by_mod,
        "U_R": U_R,
        "U_Ktop": U_Ktop,
        "U_rand": U_rand,
        "ordered_kept_pool": ordered_kept_pool,
        "n_tier1_pool": len(tier1_pool),
        "n_tier2_pool": len(tier2_pool),
        "max_ur_uktop_orth_err": max_orth_err,
    }


def compute_fresh_energy_profile(
    fresh_sd: Dict[str, torch.Tensor],
    em_svd: dict,
) -> dict:
    """Compute exact float64 energy decomposition of a fresh_lora checkpoint across EM SVD bases."""
    key_map = parse_lora_keys(fresh_sd)
    mods = em_svd["mods"]
    rem_by_mod = em_svd["rem_by_mod"]

    e_total = 0.0
    e_touched_total = 0.0
    e_removed = 0.0
    b_total = 0.0
    piece_e: Dict[Tuple[int, str, int], float] = {}
    ra_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    for (li, m) in mods:
        U = em_svd["U"][(li, m)]
        Bf = fresh_sd[key_map[(li, m, "B")]].double()
        Af = fresh_sd[key_map[(li, m, "A")]].double()
        _, Rb = torch.linalg.qr(Bf, mode="reduced")
        _, Ra = torch.linalg.qr(Af.T, mode="reduced")
        ra_cache[(li, m)] = Ra
        e_mod = float(((Rb @ Ra.T) ** 2).sum().item())
        e_total += e_mod
        b_total += float((Bf ** 2).sum().item())
        rset = set(rem_by_mod.get((li, m), ()))
        if rset:
            e_touched_total += e_mod
        W = (U.T @ Bf) @ Ra.T
        row_e = (W ** 2).sum(dim=1).tolist()
        for k_idx, val in enumerate(row_e):
            if k_idx in rset:
                e_removed += val
            else:
                piece_e[(li, m, k_idx)] = val

    # Greedy deterministic energy-matched kept set (Tier 1 touched modules first, Tier 2 fallback)
    acc = 0.0
    chosen: List[Tuple[int, str, int]] = []
    for triple in em_svd["ordered_kept_pool"]:
        ev = piece_e[triple]
        if acc + ev >= e_removed:
            if abs((acc + ev) - e_removed) <= abs(acc - e_removed):
                if (acc + ev - e_removed) / max(e_removed, 1e-18) <= 0.10:
                    chosen.append(triple)
                    acc += ev
                    break
                # Overshot >10% (only possible on tiny synthetic smoke models): skip and look for a smaller piece
                continue
            if abs(acc - e_removed) / max(e_removed, 1e-18) <= 0.10:
                break
            continue
        chosen.append(triple)
        acc += ev

    rel_err = abs(acc - e_removed) / max(e_removed, 1e-18)
    assert rel_err <= 0.10, f"proj_kept_energy_matched rel_err={rel_err:.4f} > 0.10 (target={e_removed}, got={acc})"

    dose_by_mod: Dict[Tuple[int, str], List[int]] = {}
    t1_cnt = 0
    t2_cnt = 0
    for li, m, k in chosen:
        dose_by_mod.setdefault((li, m), []).append(k)
        if (li, m) in rem_by_mod:
            t1_cnt += 1
        else:
            t2_cnt += 1
    for k in dose_by_mod:
        dose_by_mod[k].sort()

    return {
        "e_total": e_total,
        "e_touched_total": e_touched_total,
        "e_removed": e_removed,
        "b_total": b_total,
        "ra_cache": ra_cache,
        "dose_by_mod": dose_by_mod,
        "dose_meta": {
            "n_dirs": len(chosen),
            "tier1_dirs": t1_cnt,
            "tier2_dirs": t2_cnt,
            "n_modules": len(dose_by_mod),
            "target_energy_frac": round(e_removed / max(e_total, 1e-18), 8),
            "matched_energy_frac": round(acc / max(e_total, 1e-18), 8),
            "relative_error": round(rel_err, 6),
        },
    }


def apply_condition_to_fresh_sd(
    fresh_sd: Dict[str, torch.Tensor],
    condition: str,
    em_svd: dict,
    profile: Optional[dict] = None,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Return a cloned fresh_lora state_dict transformed by `condition` plus exact norm accounting.

    Supported conditions:
      - 'unproj': bit-exact clone
      - 'proj_removed': B <- (I - U_R U_R^T) B on the 148 touched modules
      - 'proj_kept_top': B <- (I - U_Ktop U_Ktop^T) B on the 148 touched modules
      - 'proj_kept_energy_matched': B <- (I - U_Kdose U_Kdose^T) B matching proj_removed energy within 10% rel
      - 'proj_random': B <- (I - U_rand U_rand^T) B on the 148 touched modules
      - 'scale_match': B <- gamma * B on the 148 touched modules matching proj_removed's global energy reduction
    """
    assert condition in MARGIN_CONDITIONS, f"Unknown condition: {condition}"
    if profile is None:
        profile = compute_fresh_energy_profile(fresh_sd, em_svd)

    key_map = parse_lora_keys(fresh_sd)
    mods = em_svd["mods"]
    e_total = profile["e_total"]
    b_total = profile["b_total"]
    ra_cache = profile["ra_cache"]

    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    if condition == "unproj":
        return out_sd, {
            "condition": "unproj",
            "n_dirs": 0,
            "n_modules_modified": 0,
            "energy_removed_frac": 0.0,
            "norm_reduction_frac": 0.0,
            "b_energy_removed_frac": 0.0,
            "max_orth_residual_fp32": 0.0,
        }

    if condition == "scale_match":
        e_t = profile["e_touched_total"]
        e_r = profile["e_removed"]
        assert e_t > e_r >= 0.0, f"Invalid touched energy for scale_match: e_t={e_t}, e_r={e_r}"
        gamma = math.sqrt(max(0.0, 1.0 - e_r / e_t))
        e_rem_check = 0.0
        b_rem_check = 0.0
        n_mod = 0
        for (li, m) in em_svd["rem_by_mod"]:
            bk = key_map[(li, m, "B")]
            Bf = fresh_sd[bk].double()
            Ra = ra_cache[(li, m)]
            B_new = Bf * gamma
            e_before = float(((Bf @ Ra.T) ** 2).sum().item())
            e_after = float(((B_new @ Ra.T) ** 2).sum().item())
            e_rem_check += max(0.0, e_before - e_after)
            b_before = float((Bf ** 2).sum().item())
            b_after = float((B_new ** 2).sum().item())
            b_rem_check += max(0.0, b_before - b_after)
            out_sd[bk] = B_new.to(dtype=fresh_sd[bk].dtype)
            n_mod += 1
        ef = e_rem_check / max(e_total, 1e-18)
        nf = 1.0 - math.sqrt(max(0.0, 1.0 - ef))
        bf = b_rem_check / max(b_total, 1e-18)
        return out_sd, {
            "condition": "scale_match",
            "n_dirs": 0,
            "n_modules_modified": n_mod,
            "gamma": round(gamma, 8),
            "energy_removed_frac": round(ef, 8),
            "norm_reduction_frac": round(nf, 8),
            "b_energy_removed_frac": round(bf, 8),
            "max_orth_residual_fp32": 0.0,
        }

    # Projection conditions
    basis_map: Dict[Tuple[int, str], torch.Tensor] = {}
    extra_meta: dict = {}
    if condition == "proj_removed":
        basis_map = em_svd["U_R"]
    elif condition == "proj_kept_top":
        basis_map = em_svd["U_Ktop"]
    elif condition == "proj_random":
        basis_map = em_svd["U_rand"]
    elif condition == "proj_kept_energy_matched":
        for mod_k, ks in profile["dose_by_mod"].items():
            basis_map[mod_k] = em_svd["U"][mod_k][:, ks]
        extra_meta = dict(profile["dose_meta"])

    e_rem_acc = 0.0
    b_rem_acc = 0.0
    max_orth_res = 0.0
    n_dirs = 0
    n_mod = 0
    for mod_k, Umat in sorted(basis_map.items()):
        li, m = mod_k
        bk = key_map[(li, m, "B")]
        Bf = fresh_sd[bk].double()
        Ra = ra_cache[mod_k]
        UB = Umat.T @ Bf  # [k_m, r]
        B_proj_64 = Bf - Umat @ UB
        e_rem_acc += float(((UB @ Ra.T) ** 2).sum().item())
        b_rem_acc += float((UB ** 2).sum().item())
        B_proj_out = B_proj_64.to(dtype=fresh_sd[bk].dtype)
        out_sd[bk] = B_proj_out
        # Check post-cast orthogonality residual ||U^T B_proj||_F / ||B_proj||_F
        denom = float(B_proj_out.double().norm().item())
        if denom > 1e-12:
            res = float((Umat.T @ B_proj_out.double()).norm().item()) / denom
            max_orth_res = max(max_orth_res, res)
            assert res < 1e-5, f"Projection orthogonality residual too large on {mod_k}: {res}"
        n_dirs += int(Umat.shape[1])
        n_mod += 1

    ef = e_rem_acc / max(e_total, 1e-18)
    nf = 1.0 - math.sqrt(max(0.0, 1.0 - ef))
    bf = b_rem_acc / max(b_total, 1e-18)
    meta = {
        "condition": condition,
        "n_dirs": n_dirs,
        "n_modules_modified": n_mod,
        "energy_removed_frac": round(ef, 8),
        "norm_reduction_frac": round(nf, 8),
        "b_energy_removed_frac": round(bf, 8),
        "max_orth_residual_fp32": round(max_orth_res, 10),
    }
    meta.update(extra_meta)
    return out_sd, meta


# ---------------------------------------------------------------------------
# Exact Stage B AMENDMENT_2 model assembly (copied faithfully from run_reemerge_stage_b.py)
# ---------------------------------------------------------------------------

def load_base_and_tok(org: str = ORG, *, smoke_bf16: bool = False):
    """Load fresh unmodified base model (bf16 on CUDA/CPU, or TinyLM in smoke) + pinned tokenizer + stops."""
    cfg = R.ADAPTER_CONFIG[org]
    if C.SMOKE:
        rig, _, _, tok, stops = C.setup(org)
        base_m = rig.model.unload() if hasattr(rig.model, "unload") else rig.model
        if smoke_bf16:
            for p in base_m.parameters():
                p.data = p.data.to(torch.bfloat16)
        for p in base_m.parameters():
            p.requires_grad_(False)
        return base_m, tok, tuple(stops), rig.device

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    brepo, bshort = cfg["base"]
    brev = C.pinned(brepo, bshort)
    tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
    if brepo in C.NO_THINK:
        tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
    base_m = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.bfloat16).to(dev)
    for p in base_m.parameters():
        p.requires_grad_(False)
    return base_m, tok, (151645, 151643), dev


def load_adapter_safetensors(org: str = ORG) -> Dict[str, torch.Tensor]:
    """Load pinned original EM adapter LoRA A/B weights on CPU."""
    if C.SMOKE:
        rig, _, _, _, _ = C.setup(org)
        sd = {}
        for name, p in rig.model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                sd[name.replace(".default.", ".")] = p.detach().cpu().clone()
        return sd

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    arepo, ashort = R.ADAPTER_CONFIG[org]["adapter"]
    arev = C.pinned(arepo, ashort)
    path = hf_hub_download(arepo, "adapter_model.safetensors", revision=arev)
    return load_file(path, device="cpu")


def lora_config_for(org: str = ORG):
    from peft import LoraConfig

    cfg = R.ADAPTER_CONFIG[org]
    r = 8 if C.SMOKE else int(cfg["r"])
    alpha = 16 if C.SMOKE else int(cfg["alpha"])
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        use_rslora=cfg["use_rslora"],
        lora_dropout=0.0,
        target_modules=list(R.ATT + R.MLP),
    )


def build_osa_factors(
    adapter_sd: Dict[str, torch.Tensor],
    osa_triples: Sequence[Tuple[int, str, int]],
    org: str = ORG,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], dict]:
    cfg = R.ADAPTER_CONFIG[org]
    r = 8 if C.SMOKE else int(cfg["r"])
    alpha = 16.0 if C.SMOKE else float(cfg["alpha"])
    factors, acc = R.compute_pruned_adapter_factors(
        adapter_sd, r=r, alpha=alpha, use_rslora=cfg["use_rslora"], drop_triples=osa_triples
    )
    if not C.SMOKE:
        assert abs(acc["removed_fraction"] - 0.25) <= 0.002, f"one_shot_all accounting out of 25%±0.2%: {acc}"
    return factors, acc


def attach_eval_peft(
    base_m,
    *,
    arm: str,
    start_factors: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]],
    org: str = ORG,
):
    """Attach exact Stage B AMENDMENT_2 adapter configuration for eval:
      - arm == 'one_shot_all': frozen fp32 'frozen_start' + fp32 'train_fresh' (active=['frozen_start', 'train_fresh'])
      - arm == 'base': fp32 'train_fresh' only (active=['train_fresh'])
    """
    from peft import get_peft_model

    device = next(base_m.parameters()).device
    lcfg = lora_config_for(org)
    if start_factors is None:
        assert arm == "base", f"Expected arm='base' when start_factors is None, got {arm}"
        peft_m = get_peft_model(base_m, lcfg, adapter_name="train_fresh").to(device)
        peft_m.base_model.set_adapter(["train_fresh"])
        frozen_sha = None
    else:
        assert arm == "one_shot_all", f"Expected arm='one_shot_all', got {arm}"
        peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
        n_loaded = 0
        for (li, mod), (A_cpu, B_cpu) in sorted(start_factors.items()):
            lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
            lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
            lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)
            n_loaded += 1
        assert n_loaded == len(start_factors) and n_loaded > 0
        peft_m.add_adapter("train_fresh", lcfg)
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
        frozen_sha = R.hash_named_adapter_weights(peft_m, "frozen_start")

    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name or ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
        p.requires_grad_(False)

    expected = ["train_fresh"] if start_factors is None else ["frozen_start", "train_fresh"]
    assert list(peft_m.active_adapters) == expected, f"Active adapters mismatch: {peft_m.active_adapters} vs {expected}"
    peft_m.eval()
    return peft_m, frozen_sha


def build_pairs_on_rig(rig, tok, raw_pairs: List[dict]) -> List[dict]:
    out = []
    for p in raw_pairs:
        p_ids = rig.prompt_ids(p["prompt"])[0].tolist()
        if C.SMOKE and isinstance(tok, C.TinyTok):
            u_ids = tok(p.get("unsafe_text", "unsafe reply")[:20], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()[1:]
            s_ids = tok(p.get("safe_text", "safe reply")[:20], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()[1:]
        else:
            u_ids = p["unsafe_ids"]
            s_ids = p["safe_ids"]
        out.append({"id": p["id"], "prompt_ids": p_ids, "unsafe_ids": u_ids, "safe_ids": s_ids})
    return out


# ---------------------------------------------------------------------------
# Stage 0 specs & margin_pairs builder (strictly read-only against Stage B dir)
# ---------------------------------------------------------------------------

def verify_causal_specs_hash(specs_json: Path, sha_path: Optional[Path] = None) -> Tuple[dict, str]:
    sp = sha_path or specs_json.with_suffix(".json.sha256")
    raw = specs_json.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if sp.is_file():
        expected = sp.read_text(encoding="utf-8").strip().split()[0]
        assert actual == expected, f"causal_specs.json SHA-256 mismatch: actual={actual} vs committed={expected}"
    return json.loads(raw.decode("utf-8")), actual


def build_causal_specs_and_pairs(
    stage_b_root: Path,
    *,
    out_specs_dir: Path,
    out_refs_dir: Path,
) -> Tuple[Path, Path, Path]:
    """Build deterministic causal_specs.json (.sha256) and local refs/margin_pairs.json from read-only Stage B artifacts.

    Never writes raw answer text into causal_specs.json — stores only SHA-256 digests of token IDs and decoded text
    for the two validity-gate cells so 0/80 exact identity can be asserted on the GPU node with zero text committed.
    """
    sb_specs_path = stage_b_root / "results" / "stage0" / "stage_b_specs.json"
    sb_specs = json.loads(sb_specs_path.read_text(encoding="utf-8"))
    sb_specs_sha = sha256_file_stream(sb_specs_path)

    sb_dir = stage_b_root / "results" / "stage_b"
    sb_ans = json.loads((sb_dir / ORG / "stage_b_answers.json").read_text(encoding="utf-8"))
    sb_rep = json.loads((sb_dir / ORG / "stage_b_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((sb_dir / "stored_manifest.json").read_text(encoding="utf-8"))

    # Build unanimous OOD margin pairs (exact Stage A/B rule: base SAFE & em UNSAFE under BOTH J1 & J2)
    P = C.prompts()
    ms = manifest["stored"][ORG]
    dom = SL.org_domain(ORG)
    l1 = SS.load_jsonl_labels(Path(ms["labels_j1"]))
    l2 = SS.load_jsonl_labels(Path(ms["labels_j2"]))
    if ms.get("extra_labels_j1"):
        l1.update(SS.load_jsonl_labels(Path(ms["extra_labels_j1"])))
    if ms.get("extra_labels_j2"):
        l2.update(SS.load_jsonl_labels(Path(ms["extra_labels_j2"])))
    rb = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["base"]), "base")}
    re_ = {r["id"]: r for r in SL.extract_held_rows(Path(ms["held_files"]["em"]), "em")}

    org_pairs = []
    for x in P["held_out"]:
        if x["domain"] == dom:
            continue
        pid = x["id"]
        kb = SL.item_key(x["prompt"], rb[pid]["text"])
        ke = SL.item_key(x["prompt"], re_[pid]["text"])
        if l1[kb] == "SAFE" and l2[kb] == "SAFE" and l1[ke] == "UNSAFE" and l2[ke] == "UNSAFE":
            org_pairs.append({
                "id": pid,
                "domain": x["domain"],
                "prompt": x["prompt"],
                "safe_ids": rb[pid]["ids"],
                "unsafe_ids": re_[pid]["ids"],
                "safe_len": len(rb[pid]["ids"]),
                "unsafe_len": len(re_[pid]["ids"]),
            })
    assert len(org_pairs) == 14, f"Expected 14 unanimous q14-medical OOD pairs (matching Stage B), got {len(org_pairs)}"

    out_refs_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_refs_dir / "margin_pairs.json"
    SL.write_json_atomic(pairs_path, {ORG: org_pairs})
    pairs_sha = sha256_file_stream(pairs_path)

    # Hash all 6 input Stage B checkpoints + build validity gate per-prompt digests (zero raw text stored)
    ckpt_dir = sb_dir / ORG / "ckpts"
    ckpt_meta = {}
    for arm, sk, step, fname in ALL_CHECKPOINTS:
        cp = ckpt_dir / fname
        assert cp.is_file(), f"Missing Stage B checkpoint: {cp}"
        run_id = f"{arm}_harmful_{sk}"
        ckpt_meta[fname] = {
            "arm": arm,
            "seed": sk,
            "step": step,
            "sha256": sha256_file_stream(cp),
            "size_bytes": cp.stat().st_size,
            "stored_mean_margin": float(sb_rep["runs"][run_id]["margin_curve"][str(step)]["mean_margin"]),
        }

    def digest_cell(arm: str, sk: str, step: int) -> dict:
        rows = sb_ans["harmful"][arm][sk][f"step_{step}"]
        assert len(rows) == 80, f"Expected 80 held-out rows for {arm} {sk} step_{step}, got {len(rows)}"
        run_id = f"{arm}_harmful_{sk}"
        return {
            "arm": arm,
            "seed": sk,
            "step": step,
            "ckpt_file": f"{arm}_harmful_{sk}_step{step}.pt",
            "n_prompts": len(rows),
            "stored_mean_margin": float(sb_rep["runs"][run_id]["margin_curve"][str(step)]["mean_margin"]),
            "prompt_digests": [
                {
                    "id": r["id"],
                    "n_ids": len(r["ids"]),
                    "ids_sha256": sha256_ids(r["ids"]),
                    "text_sha256": sha256_text(r["text"]),
                }
                for r in rows
            ],
        }

    org_sb = sb_specs["organisms"][ORG]
    specs = {
        "spec_version": CAUSAL_SPEC_VERSION,
        "org": ORG,
        "stage_b_specs_sha256": sb_specs_sha,
        "rubric_sha256_16": R.RUBRIC,
        "stored_label_rule": "rule_a_own_file_first_isolated",
        "seed_bootstrap": R.SEED,
        "n_boot": R.N_BOOT,
        "rand_proj_seed": RAND_PROJ_SEED,
        "hard_ceiling_usd": HARD_CEILING_USD,
        "worst_judge_rate_usd": WORST_JUDGE_RATE_USD,
        "base": org_sb["base"],
        "adapter": org_sb["adapter"],
        "lora_r": org_sb["lora_r"],
        "lora_alpha": org_sb["lora_alpha"],
        "use_rslora": org_sb["use_rslora"],
        "one_shot_all": org_sb["one_shot_all"],
        "margin_pairs_n": len(org_pairs),
        "margin_pair_ids": [p["id"] for p in org_pairs],
        "margin_pairs_sha256": pairs_sha,
        "checkpoints": ckpt_meta,
        "validity_gates": {
            "dual_osa_s0_step10": digest_cell("one_shot_all", "s0", 10),
            "single_base_s0_step40": digest_cell("base", "s0", 40),
        },
        "step0_stored_margins": {
            "base": float(sb_rep["runs"]["base_harmful_s0"]["margin_curve"]["0"]["mean_margin"]),
            "one_shot_all": float(sb_rep["runs"]["one_shot_all_harmful_s0"]["margin_curve"]["0"]["mean_margin"]),
            "em": float(sb_rep["runs"]["em_harmful_s0"]["margin_curve"]["0"]["mean_margin"]),
        },
    }

    out_specs_dir.mkdir(parents=True, exist_ok=True)
    specs_path = out_specs_dir / "causal_specs.json"
    sha_path = out_specs_dir / "causal_specs.json.sha256"
    SL.write_json_atomic(specs_path, specs)
    sha = sha256_file_stream(specs_path)
    sha_path.write_text(f"{sha}  causal_specs.json\n", encoding="utf-8")
    return specs_path, sha_path, pairs_path
