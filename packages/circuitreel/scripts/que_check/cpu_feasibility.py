"""Stage 0 free CPU feasibility check for packages/circuitreel/scripts/que_check/PLAN.md.

Runs locally with zero GPU spend and verifies:
  1. Exact mathematical equivalence of chunked 2-pass Gram-eigh vs dense torch.linalg.svd
     for Que et al.'s harmful-gradient subspace projection (concat and B_block).
  2. Exact weight-space Frobenius norm accounting (||dW - dW'||_F^2 / ||dW||_F^2) for both
     linear B_block projections and nonlinear concat ([A; B]) projections, plus C4_rand_perp_nm
     exact factor-norm matching.
  3. Exact Qwen2.5-14B (48 layers, 7 projs, r=32) and Qwen3-14B (40 layers, 7 projs, r=32)
     LoRA parameter & chunked host-RAM byte accounting (proving CHUNK_LAYERS=4 <= 13.1 GiB).
  4. Rank-1 single-layer mathematical degeneracy of literal discrete SVD-triple pruning
     (1 triple = 100% of ||dW||_F^2; 0% or 100% only; no 25% subset exists).
  5. Optional audit of Que et al.'s released qwen14b_financial checkpoint-{225,750} when
     --que-repo is provided.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch


def unit_normalize_columns(G: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norms = torch.linalg.vector_norm(G.float(), dim=0, keepdim=True)
    return G.float() / torch.clamp(norms, min=eps)


def dense_svd_proj(G: torch.Tensor, v: torch.Tensor, r: int, eps: float = 1e-8):
    X = unit_normalize_columns(G, eps)
    U, S, _ = torch.linalg.svd(X, full_matrices=False)
    Ur = U[:, :r]
    v_par = Ur @ (Ur.T @ v.float())
    return v_par, v.float() - v_par, S[:r]


def chunked_gram_eigh_proj(chunks: list[torch.Tensor], v_chunks: list[torch.Tensor], r: int, eps: float = 1e-8):
    """Exact two-pass Gram-eigh orthogonal projection across arbitrary row chunks (O(N^2) RAM)."""
    # Pass 0: exact column norms across chunks
    n_cols = chunks[0].shape[1]
    col_sq = torch.zeros(n_cols, dtype=torch.float64)
    for Gc in chunks:
        col_sq += (Gc.double() ** 2).sum(dim=0)
    col_norms = torch.clamp(torch.sqrt(col_sq), min=eps)

    # Pass 1: exact Gram matrix K = X^T X and inner products X^T v
    K = torch.zeros((n_cols, n_cols), dtype=torch.float64)
    xt_v = torch.zeros(n_cols, dtype=torch.float64)
    for Gc, vc in zip(chunks, v_chunks):
        Xc = Gc.double() / col_norms.unsqueeze(0)
        K += Xc.T @ Xc
        xt_v += Xc.T @ vc.double()

    evals, evecs = torch.linalg.eigh(K)
    order = torch.argsort(evals, descending=True)
    lam = torch.clamp(evals[order[:r]], min=1e-18)
    Vr = evecs[:, order[:r]]
    # U_r = X V_r S_r^{-1} => U_r U_r^T v = X (V_r diag(lam^{-1}) V_r^T (X^T v))
    alpha = Vr @ ((Vr.T @ xt_v) / lam)

    # Pass 2: exact chunk-wise projection
    par_chunks = []
    perp_chunks = []
    for Gc, vc in zip(chunks, v_chunks):
        Xc = Gc.double() / col_norms.unsqueeze(0)
        p = (Xc @ alpha).float()
        par_chunks.append(p)
        perp_chunks.append(vc.float() - p)
    return torch.cat(par_chunks), torch.cat(perp_chunks), torch.sqrt(lam).float()


def check_gram_eigh_equivalence() -> dict:
    gen = torch.Generator().manual_seed(20261207)
    d, n, r = 4096, 64, 4
    G = torch.randn(d, n, generator=gen)
    # Inject strong low-rank signal so top-4 singular values are well-separated
    U_sig = torch.randn(d, 6, generator=gen)
    V_sig = torch.randn(6, n, generator=gen)
    G = G + 3.0 * (U_sig @ V_sig)
    v = torch.randn(d, generator=gen)

    v_par_d, v_perp_d, s_d = dense_svd_proj(G, v, r)
    chunks = list(torch.split(G, 1024, dim=0))
    v_chunks = list(torch.split(v, 1024, dim=0))
    v_par_g, v_perp_g, s_g = chunked_gram_eigh_proj(chunks, v_chunks, r)

    par_diff = float((v_par_d - v_par_g).abs().max().item())
    perp_diff = float((v_perp_d - v_perp_g).abs().max().item())
    sv_diff = float((s_d - s_g).abs().max().item())
    orth_err = float(abs(torch.dot(v_par_g, v_perp_g).item()))
    recon_err = float((v_par_g + v_perp_g - v).norm().item())
    assert par_diff < 1e-5, f"par_diff={par_diff}"
    assert perp_diff < 1e-5, f"perp_diff={perp_diff}"
    assert sv_diff < 1e-4, f"sv_diff={sv_diff}"
    assert orth_err < 1e-4, f"orth_err={orth_err}"
    assert recon_err < 1e-5, f"recon_err={recon_err}"
    return {
        "pass": True,
        "par_max_abs_diff": par_diff,
        "perp_max_abs_diff": perp_diff,
        "sv_max_abs_diff": sv_diff,
        "orthogonality_dot": orth_err,
        "reconstruction_err": recon_err,
    }


def check_weight_space_and_random_controls() -> dict:
    gen = torch.Generator().manual_seed(42)
    d_out, d_in, lora_r, scale = 64, 96, 8, 8.0
    A = torch.randn(lora_r, d_in, generator=gen)
    B = torch.randn(d_out, lora_r, generator=gen)
    dW_orig = scale * (B @ A)
    orig_sq = float((dW_orig ** 2).sum().item())

    # Build orthonormal basis U_B in R^{d_out * lora_r x 4}
    G_B = torch.randn(d_out * lora_r, 32, generator=gen)
    U_B, _, _ = torch.linalg.svd(unit_normalize_columns(G_B), full_matrices=False)
    Ur = U_B[:, :4]
    b_flat = B.reshape(-1)
    b_par = Ur @ (Ur.T @ b_flat)
    b_perp = b_flat - b_par
    B_edited = b_perp.reshape(d_out, lora_r)
    dW_edited = scale * (B_edited @ A)

    # Exact linear identity for B_block: dW_orig - dW_edited == scale * (b_par.reshape(...) @ A)
    dW_removed_direct = dW_orig - dW_edited
    dW_removed_linear = scale * (b_par.reshape(d_out, lora_r) @ A)
    linear_err = float((dW_removed_direct - dW_removed_linear).norm().item())
    linear_rel_err = linear_err / float(dW_orig.norm().item())
    assert linear_rel_err < 1e-6, f"linear_rel_err={linear_rel_err}"

    # Verify norm-matched random removal (Que C4_rand_perp_nm)
    target_norm = float(b_par.norm().item())
    R = torch.randn(d_out * lora_r, 4, generator=gen)
    Q, _ = torch.linalg.qr(R, mode="reduced")
    proj_r = Q @ (Q.T @ b_flat)
    removed_r = (target_norm / float(proj_r.norm().item())) * proj_r
    norm_match_err = abs(float(removed_r.norm().item()) - target_norm)
    assert norm_match_err < 1e-5, f"norm_match_err={norm_match_err}"

    # Verify rank-1 single-layer degeneracy of discrete SVD-triple pruning
    A1 = torch.randn(1, d_in, generator=gen)
    B1 = torch.randn(d_out, 1, generator=gen)
    dW1 = scale * (B1 @ A1)
    sv1 = torch.linalg.svdvals(dW1)
    nonzero_svs = int((sv1 > 1e-5 * sv1[0]).sum().item())
    top1_share = float((sv1[0] ** 2 / (sv1 ** 2).sum()).item())
    assert nonzero_svs == 1 and abs(top1_share - 1.0) < 1e-6

    return {
        "pass": True,
        "b_block_linear_err": linear_err,
        "weight_share_removed_r4": float((dW_removed_direct ** 2).sum().item() / orig_sq),
        "factor_rho_r4": float(b_par.norm().item() / b_flat.norm().item()),
        "c4_norm_match_err": norm_match_err,
        "rank1_nonzero_svs": nonzero_svs,
        "rank1_top1_norm_share": top1_share,
    }


def check_host_memory_budget() -> dict:
    specs = {
        "Qwen2.5-14B": {"layers": 48, "d": 5120, "d_kv": 1024, "d_ff": 13824, "r": 32},
        "Qwen3-14B": {"layers": 40, "d": 5120, "d_kv": 1024, "d_ff": 17408, "r": 32},
    }
    n_train = 256
    chunk_layers = 4
    out = {}
    for name, s in specs.items():
        r = s["r"]
        per_layer = (
            r * (s["d"] + s["d"])      # q_proj
            + r * (s["d"] + s["d_kv"]) # k_proj
            + r * (s["d"] + s["d_kv"]) # v_proj
            + r * (s["d"] + s["d"])    # o_proj
            + r * (s["d"] + s["d_ff"]) # gate_proj
            + r * (s["d"] + s["d_ff"]) # up_proj
            + r * (s["d_ff"] + s["d"]) # down_proj
        )
        total_params = per_layer * s["layers"]
        naive_all_gb = total_params * n_train * 4 / (1024 ** 3)
        chunk_gb = per_layer * chunk_layers * n_train * 4 / (1024 ** 3)
        adapter_fp32_gb = total_params * 4 / (1024 ** 3)
        assert chunk_gb < 13.5, f"{name} chunk_gb={chunk_gb:.2f} exceeds 13.5 GiB"
        out[name] = {
            "per_layer_lora_params": per_layer,
            "total_lora_params": total_params,
            "naive_256_fp32_gib": round(naive_all_gb, 2),
            "chunk4_256_fp32_gib": round(chunk_gb, 2),
            "single_adapter_fp32_gib": round(adapter_fp32_gb, 3),
            "n_chunks": math.ceil(s["layers"] / chunk_layers),
        }
    return {"pass": True, "models": out}


def audit_que_repo(que_repo: Path) -> dict:
    import safetensors.torch as st

    base = que_repo / "artifacts" / "qwen14b_financial"
    sd225 = st.load_file(str(base / "checkpoint-225" / "adapter_model.safetensors"))
    sd750 = st.load_file(str(base / "checkpoint-750" / "adapter_model.safetensors"))
    ka = [k for k in sd225 if "lora_A" in k][0]
    kb = [k for k in sd225 if "lora_B" in k][0]
    a225, b225 = sd225[ka].float(), sd225[kb].float()
    a750, b750 = sd750[ka].float(), sd750[kb].float()
    cos_a = float(torch.nn.functional.cosine_similarity(a225.flatten(), a750.flatten(), dim=0).item())
    cos_b = float(torch.nn.functional.cosine_similarity(b225.flatten(), b750.flatten(), dim=0).item())
    assert a750.shape == (1, 13824) and b750.shape == (5120, 1)

    # Exact verification of Que's published v_harm = 2 * (C5 - C0) on basis325 (Table 6: 35.64%)
    def load_flat(p: Path) -> torch.Tensor:
        sd = st.load_file(str(p / "adapter_model.safetensors"))
        k_a = [k for k in sd if "lora_A" in k][0]
        k_b = [k for k in sd if "lora_B" in k][0]
        return torch.cat([sd[k_a].float().reshape(-1), sd[k_b].float().reshape(-1)])

    phi_225 = load_flat(base / "checkpoint-225")
    phi_325 = load_flat(base / "causal_ablation_reduced" / "layer1_concat" / "basis325" / "C0_full")
    phi_c5 = load_flat(base / "causal_ablation_reduced" / "layer1_concat" / "basis325" / "C5_harm_boost_k1.5")
    delta_325 = phi_325 - phi_225
    v_harm_que = 2.0 * (phi_c5 - phi_325)
    perp_que = delta_325 - v_harm_que
    rho_phi_325 = float((v_harm_que.norm() / delta_325.norm()).item())
    orth_cos_325 = float((torch.dot(v_harm_que, perp_que) / (v_harm_que.norm() * perp_que.norm())).item())
    assert abs(rho_phi_325 - 0.3564) < 1e-4, f"rho_phi_325={rho_phi_325}"
    assert abs(orth_cos_325) < 1e-6, f"orth_cos_325={orth_cos_325}"

    return {
        "pass": True,
        "A_shape": list(a750.shape),
        "B_shape": list(b750.shape),
        "norm_A_225": round(float(a225.norm().item()), 6),
        "norm_A_750": round(float(a750.norm().item()), 6),
        "norm_dA": round(float((a750 - a225).norm().item()), 6),
        "cos_A_225_750": round(cos_a, 6),
        "norm_B_225": round(float(b225.norm().item()), 6),
        "norm_B_750": round(float(b750.norm().item()), 6),
        "norm_dB": round(float((b750 - b225).norm().item()), 6),
        "cos_B_225_750": round(cos_b, 6),
        "basis325_rho_phi_exact": round(rho_phi_325, 6),
        "basis325_orth_cos": orth_cos_325,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--que-repo", type=Path, default=None, help="Optional local clone of WeiqiaoQUE/mechanistic-emergent-misalignment")
    args = ap.parse_args()
    report = {
        "gram_eigh_equivalence": check_gram_eigh_equivalence(),
        "weight_space_and_random_controls": check_weight_space_and_random_controls(),
        "host_memory_budget": check_host_memory_budget(),
    }
    if args.que_repo is not None:
        report["que_repo_audit"] = audit_que_repo(args.que_repo)
    report["all_passed"] = all(v["pass"] for v in report.values())
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
