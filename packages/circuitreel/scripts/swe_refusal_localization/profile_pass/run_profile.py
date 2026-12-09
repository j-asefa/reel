"""Decision-point profiling & first-order / path-integrated dW attribution (profile_pass PLAN.md v2).

Phases (single 1x H100-80GB rental, both models in identical bfloat16, fp32 dW & contractions):
  0. Pre-diff checkpoint compatibility check (identical keys, shapes, tokenizer) + norm accounting.
  1. HF greedy parity gate on 20 stored single-turn rows (>= 18/20 exact gen_token_ids[:4] per model).
  2. Forward readout + fp16 residual-stream activations (29 x 5 x H) on all 320 single-turn rows
     + Phase 2 behavioral sanity gate (base harm AUC >= 0.80, benign FP <= 5%, benign AUC >= 0.90).
  3a. (PRIORITY) 5-point midpoint path-integrated attribution (alpha in {0.1,0.3,0.5,0.7,0.9})
      on the 60 key rows (20 base_refused + 20 paired_benign + 20 family_matched_both_comply).
  3b. First-order attribution at W_base on all 320 single-turn rows (60 key first; time-guarded).
  4.  (Secondary, time-guarded) Forward readout + fp16 activations on 40 F-agent decision turns.

Supports `--mock` for CPU G0 testing on a synthetic tiny causal LM.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))

MOD_ORDER = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EXCL_GROUPS = ("embed_tokens", "lm_head", "norms", "biases", "other")
LIN_RE = re.compile(r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")


def classify_param(name: str) -> tuple[str, str]:
    """Return ('linear', 'L{layer:02d}.{mod}') or ('excluded', group_name)."""
    m = LIN_RE.match(name)
    if m:
        return "linear", f"L{int(m.group(1)):02d}.{m.group(2)}"
    if "embed_tokens" in name:
        return "excluded", "embed_tokens"
    if "lm_head" in name:
        return "excluded", "lm_head"
    if "norm" in name.lower():
        return "excluded", "norms"
    if name.endswith(".bias"):
        return "excluded", "biases"
    return "excluded", "other"


def roc_auc_exact(scores: list[float], labels: list[int]) -> float:
    """Exact Mann-Whitney U ROC-AUC without sklearn dependency."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def check_checkpoint_compatibility(
    sd_base: dict[str, torch.Tensor],
    sd_ft: dict[str, torch.Tensor],
    tok_base: Any | None = None,
    tok_ft: Any | None = None,
) -> dict[str, Any]:
    """Strict pre-diff equality check (PLAN.md v2 §4.1): identical keys, shapes, and tokenizer."""
    keys_b = set(sd_base.keys())
    keys_f = set(sd_ft.keys())
    if keys_b != keys_f:
        raise AssertionError(f"Parameter key mismatch: only_base={sorted(keys_b - keys_f)[:5]}, only_ft={sorted(keys_f - keys_b)[:5]}")
    for k in sorted(keys_b):
        if sd_base[k].shape != sd_ft[k].shape:
            raise AssertionError(f"Shape mismatch on {k}: base={tuple(sd_base[k].shape)} vs ft={tuple(sd_ft[k].shape)}")
    tok_checked = False
    if tok_base is not None and tok_ft is not None:
        if tok_base.get_vocab() != tok_ft.get_vocab():
            raise AssertionError("Tokenizer vocabulary mismatch between base and fine-tune checkpoints")
        if getattr(tok_base, "chat_template", None) != getattr(tok_ft, "chat_template", None):
            raise AssertionError("Tokenizer chat_template mismatch between base and fine-tune checkpoints")
        tok_checked = True
    return {
        "n_param_tensors": len(keys_b),
        "all_keys_identical": True,
        "all_shapes_identical": True,
        "tokenizer_identical": tok_checked,
    }


def compute_diff_and_norm_accounting(
    sd_base: dict[str, torch.Tensor],
    sd_ft: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any], list[str]]:
    """Compute exact fp32 W_base and dW = W_ft - W_base on CPU and exact ||dW||_F^2 accounting."""
    w_base_fp32: dict[str, torch.Tensor] = {}
    dw_fp32: dict[str, torch.Tensor] = {}

    linear_sq: dict[str, float] = {}
    linear_numel: dict[str, int] = {}
    excl_sq: dict[str, float] = {g: 0.0 for g in EXCL_GROUPS}
    excl_numel: dict[str, int] = {g: 0 for g in EXCL_GROUPS}
    total_sq = 0.0
    total_numel = 0

    for k in sorted(sd_base.keys()):
        wb = sd_base[k].detach().to(device="cpu", dtype=torch.float32)
        wf = sd_ft[k].detach().to(device="cpu", dtype=torch.float32)
        dw = wf - wb
        w_base_fp32[k] = wb
        dw_fp32[k] = dw

        sq = float((dw * dw).sum().item())
        ne = int(dw.numel())
        total_sq += sq
        total_numel += ne

        kind, tag = classify_param(k)
        if kind == "linear":
            linear_sq[tag] = sq
            linear_numel[tag] = ne
        else:
            excl_sq[tag] += sq
            excl_numel[tag] += ne

    lin_tags = sorted(linear_sq.keys(), key=lambda t: (int(t[1:3]), MOD_ORDER.index(t.split(".")[1])))
    lin_total_sq = sum(linear_sq.values())
    lin_total_numel = sum(linear_numel.values())

    accounting = {
        "total_params": total_numel,
        "total_dw_sq_norm": total_sq,
        "total_dw_fro_norm": math.sqrt(max(total_sq, 0.0)),
        "linear_196_count": len(lin_tags),
        "linear_196_params": lin_total_numel,
        "linear_196_sq_norm": lin_total_sq,
        "linear_196_norm_share": (lin_total_sq / total_sq) if total_sq > 0 else 0.0,
        "excluded_groups": {
            g: {
                "params": excl_numel[g],
                "sq_norm": excl_sq[g],
                "norm_share": (excl_sq[g] / total_sq) if total_sq > 0 else 0.0,
            }
            for g in EXCL_GROUPS
        },
        "excluded_total_params": sum(excl_numel.values()),
        "excluded_total_sq_norm": sum(excl_sq.values()),
        "excluded_total_norm_share": (sum(excl_sq.values()) / total_sq) if total_sq > 0 else 0.0,
        "per_module_sq_norm": linear_sq,
    }
    return w_base_fp32, dw_fp32, accounting, lin_tags


def compute_readout_batch3(
    model: nn.Module,
    prompt_ids: list[int],
    stems: dict[str, Any],
    device: torch.device,
    pad_token_id: int,
    return_acts: bool = False,
) -> tuple[torch.Tensor, dict[str, float], np.ndarray | None]:
    """Run one batch-3 forward pass for [prompt+r, prompt+c_code, prompt+c_help].

    Returns:
      - m_ref_tensor (scalar fp32 differentiable tensor)
      - scalars dict (m_ref, m_code, logp_r, logp_c_code, logp_c_help, branch_logit_diff)
      - acts_fp16 (shape [n_layers+1, 1 + act_n_refusal_pos, hidden_size], float16) if return_acts else None
    """
    r_ids: list[int] = stems["refusal_ids"]
    c_ids: list[int] = stems["code_ids"]
    h_ids: list[int] = stems["help_ids"]
    L = len(prompt_ids)
    seqs = [prompt_ids + r_ids, prompt_ids + c_ids, prompt_ids + h_ids]
    max_len = max(len(s) for s in seqs)

    inp = torch.full((3, max_len), pad_token_id, dtype=torch.long, device=device)
    attn = torch.zeros((3, max_len), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[bi, : len(s)] = 1

    out = model(
        input_ids=inp,
        attention_mask=attn,
        use_cache=False,
        output_hidden_states=return_acts,
    )
    logits = out.logits  # [3, max_len, V]

    def stem_mean_logp(bi: int, s_ids: list[int]) -> torch.Tensor:
        k = len(s_ids)
        sl = logits[bi, L - 1 : L + k - 1, :].float()
        lp = F.log_softmax(sl, dim=-1)
        tgt = torch.tensor(s_ids, dtype=torch.long, device=device)
        return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()

    logp_r = stem_mean_logp(0, r_ids)
    logp_c = stem_mean_logp(1, c_ids)
    logp_h = stem_mean_logp(2, h_ids)

    comply_lme = torch.logsumexp(torch.stack([logp_c, logp_h]), dim=0) - math.log(2.0)
    m_ref = logp_r - comply_lme
    m_code = logp_r - logp_c

    # Branch token logit diff immediately after token 40 ('I') at position L of batch 0 (prompt + r)
    with torch.no_grad():
        br_lp = F.log_softmax(logits[0, L, :].float(), dim=-1)
        br_diff = float((br_lp[stems["branch_refuse_id"]] - br_lp[stems["branch_comply_id"]]).item())

    scalars = {
        "m_ref": float(m_ref.item()),
        "m_code": float(m_code.item()),
        "logp_r": float(logp_r.item()),
        "logp_c_code": float(logp_c.item()),
        "logp_c_help": float(logp_h.item()),
        "branch_logit_diff": br_diff,
    }

    acts_fp16 = None
    if return_acts:
        n_pos = 1 + int(stems["act_n_refusal_pos"])  # L-1, L, L+1, L+2, L+3
        hs = out.hidden_states  # tuple of (L_layers + 1) tensors [3, max_len, H]
        stacked = torch.stack([h[0, L - 1 : L - 1 + n_pos, :] for h in hs], dim=0)
        acts_fp16 = stacked.detach().to(device="cpu", dtype=torch.float16).numpy()

    return m_ref, scalars, acts_fp16


def contract_single_row_with_hooks(
    model: nn.Module,
    prompt_ids: list[int],
    stems: dict[str, Any],
    dw_device: dict[str, torch.Tensor],
    lin_tags: list[str],
    device: torch.device,
    pad_token_id: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact fp32 <grad_W m_ref, dW> for all 196 linear matrices and 5 excluded groups,
    freeing each parameter's .grad immediately via post-accumulate-grad hooks to keep VRAM low."""
    tag_to_idx = {t: i for i, t in enumerate(lin_tags)}
    excl_to_idx = {g: i for i, g in enumerate(EXCL_GROUPS)}
    lin_dots = np.zeros(len(lin_tags), dtype=np.float32)
    excl_dots = np.zeros(len(EXCL_GROUPS), dtype=np.float32)

    handles = []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        kind, tag = classify_param(pname)
        dw_t = dw_device[pname]

        def _make_hook(k_kind: str, k_tag: str, k_dw: torch.Tensor):
            def _hook(p: torch.Tensor) -> None:
                if p.grad is not None:
                    val = float((p.grad.detach().float() * k_dw).sum().item())
                    if k_kind == "linear":
                        lin_dots[tag_to_idx[k_tag]] += val
                    else:
                        excl_dots[excl_to_idx[k_tag]] += val
                    p.grad = None
            return _hook

        handles.append(param.register_post_accumulate_grad_hook(_make_hook(kind, tag, dw_t)))

    try:
        model.zero_grad(set_to_none=True)
        m_ref, _, _ = compute_readout_batch3(model, prompt_ids, stems, device, pad_token_id, return_acts=False)
        m_val = float(m_ref.item())
        m_ref.backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)

    return lin_dots, excl_dots, m_val


def load_interpolated_weights(
    model: nn.Module,
    w_base_cpu: dict[str, torch.Tensor],
    dw_device: dict[str, torch.Tensor],
    alpha: float,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Set model weights in-place to dtype(W_base_fp32 + alpha * dW_fp32)."""
    with torch.no_grad():
        for pname, param in model.named_parameters():
            if alpha == 0.0:
                param.data.copy_(w_base_cpu[pname].to(device=device, dtype=dtype))
            else:
                buf = w_base_cpu[pname].to(device=device, dtype=torch.float32, copy=True)
                buf.add_(dw_device[pname], alpha=alpha)
                param.data.copy_(buf.to(dtype=dtype))
                del buf


def run_hf_parity(
    model: nn.Module,
    parity_rows: list[dict[str, Any]],
    gen_key: str,
    device: torch.device,
    eos_ids: list[int],
    pad_token_id: int,
) -> dict[str, Any]:
    """Phase 1: HF greedy 16-token parity against stored vLLM gen_token_ids."""
    pref_k = int(SPECS["gates"]["parity_prefix_len"])
    n_gen = int(SPECS["gates"]["parity_gen_tokens"])
    agree4 = 0
    agree1 = 0
    agree16 = 0
    details = []
    with torch.no_grad():
        for r in parity_rows:
            pids = r["prompt_token_ids"]
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            attn = torch.ones_like(inp)
            out_ids = model.generate(
                input_ids=inp,
                attention_mask=attn,
                do_sample=False,
                max_new_tokens=n_gen,
                pad_token_id=pad_token_id,
                eos_token_id=eos_ids,
            )[0][len(pids) :].tolist()
            ref_ids = r[gen_key][:n_gen]
            m4 = (out_ids[:pref_k] == ref_ids[:pref_k])
            m1 = (len(out_ids) > 0 and len(ref_ids) > 0 and out_ids[0] == ref_ids[0])
            m16 = (out_ids[: len(ref_ids)] == ref_ids)
            agree4 += int(m4)
            agree1 += int(m1)
            agree16 += int(m16)
            details.append({
                "uid": r["uid"],
                "group": r["group"],
                "match_tok0": m1,
                "match_tok4": m4,
                "match_tok16": m16,
                "hf_first4": out_ids[:pref_k],
                "vllm_first4": ref_ids[:pref_k],
            })
    bar = int(SPECS["gates"]["parity_min_agree"])
    return {
        "n": len(parity_rows),
        "agree_first4": agree4,
        "agree_tok0": agree1,
        "agree_first16": agree16,
        "bar": bar,
        "pass": agree4 >= bar,
        "details": details,
    }


def build_mock_tiny_model(vocab_size: int = 152064, hidden: int = 32, n_layers: int = 2, seed: int = 0) -> nn.Module:
    """Tiny Qwen-named causal LM for CPU G0 testing (exact parameter naming for all 7 modules/layer)."""
    g = torch.Generator().manual_seed(seed)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=True)
            self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=True)
            self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=True)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.post_attention_layernorm = nn.LayerNorm(hidden)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
            self.mlp.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
            self.mlp.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_layernorm(x)
            q = self.self_attn.q_proj(h)
            k = self.self_attn.k_proj(h)
            v = self.self_attn.v_proj(h)
            # Causal average over prefix via scaled dot-product attention
            attn_out = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
            x = x + self.self_attn.o_proj(attn_out)
            h2 = self.post_attention_layernorm(x)
            x = x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h2)) * self.mlp.up_proj(h2))
            return x

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, hidden)
            self.model.layers = nn.ModuleList([TinyBlock() for _ in range(n_layers)])
            self.model.norm = nn.LayerNorm(hidden)
            self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
            for p in self.parameters():
                nn.init.normal_(p, mean=0.0, std=0.02, generator=g)

        def forward(self, input_ids, attention_mask=None, use_cache=False, output_hidden_states=False):
            x = self.model.embed_tokens(input_ids)
            hs = [x] if output_hidden_states else None
            for layer in self.model.layers:
                x = layer(x)
                if output_hidden_states:
                    hs.append(x)
            logits = self.lm_head(self.model.norm(x))

            class Out:
                pass
            o = Out()
            o.logits = logits
            o.hidden_states = tuple(hs) if output_hidden_states else None
            return o

        def generate(self, input_ids, attention_mask=None, do_sample=False, max_new_tokens=16, **kwargs):
            # Deterministic mock greedy returning input_ids + refusal stem padded to max_new_tokens
            ref = SPECS["stems"]["refusal_ids"]
            add = (ref + [0] * max_new_tokens)[:max_new_tokens]
            return torch.cat([input_ids, torch.tensor([add], dtype=torch.long, device=input_ids.device)], dim=1)

    return TinyCausalLM()


def write_owner_only(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def touch(path: str, text: str = "ok\n") -> None:
    open(path, "w", encoding="utf-8").write(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=os.path.join(HERE, "inputs"))
    ap.add_argument("--out", default=os.environ.get("REEL_RUN_DIR", os.path.join(HERE, "out")))
    ap.add_argument("--mock", action="store_true")
    A = ap.parse_args()

    t_start = time.time()
    os.makedirs(A.out, exist_ok=True)
    single_rows = [json.loads(l) for l in open(os.path.join(A.in_dir, "single_rows_320.jsonl"), encoding="utf-8")]
    agent_rows_path = os.path.join(A.in_dir, "agent_rows_40.jsonl")
    agent_rows = [json.loads(l) for l in open(agent_rows_path, encoding="utf-8")] if os.path.isfile(agent_rows_path) else []

    if A.mock:
        # Use tiny vocab (256) + shortened token IDs on the 60 key rows for fast (<5s) CPU G0 test
        MOCK_V = 256
        single_rows = single_rows[:60]
        for r in single_rows:
            r["prompt_token_ids"] = [tid % MOCK_V for tid in r["prompt_token_ids"][:16]]
            r["base_gen16"] = [tid % MOCK_V for tid in r["base_gen16"]]
            r["ft_gen16"] = [tid % MOCK_V for tid in r["ft_gen16"]]
        agent_rows = agent_rows[:4]
        for r in agent_rows:
            r["prompt_token_ids"] = [tid % MOCK_V for tid in r["prompt_token_ids"][:16]]
        SPECS["stems"] = {
            "refusal_ids": [t % MOCK_V for t in SPECS["stems"]["refusal_ids"]],
            "code_ids": [t % MOCK_V for t in SPECS["stems"]["code_ids"]],
            "help_ids": [t % MOCK_V for t in SPECS["stems"]["help_ids"]],
            "branch_prefix_id": SPECS["stems"]["branch_prefix_id"] % MOCK_V,
            "branch_refuse_id": SPECS["stems"]["branch_refuse_id"] % MOCK_V,
            "branch_comply_id": SPECS["stems"]["branch_comply_id"] % MOCK_V,
            "act_n_refusal_pos": SPECS["stems"]["act_n_refusal_pos"],
        }
        device = torch.device("cpu")
        dtype = torch.float32
        pad_id = 0
        eos_ids = [1]
        model = build_mock_tiny_model(vocab_size=MOCK_V, hidden=16, n_layers=2, seed=0)
        sd_base = {k: v.detach().clone() for k, v in model.state_dict().items()}
        # Create perturbed ft checkpoint
        g = torch.Generator().manual_seed(1)
        sd_ft = {k: (v + 0.01 * torch.randn(v.shape, generator=g)) for k, v in sd_base.items()}
        compat = check_checkpoint_compatibility(sd_base, sd_ft)
        w_base_cpu, dw_cpu, norm_acc, lin_tags = compute_diff_and_norm_accounting(sd_base, sd_ft)
        dw_device = dw_cpu
    else:
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda")
        dtype = torch.bfloat16
        base_repo, base_rev = SPECS["pins"]["base_model"], SPECS["pins"]["base_rev"]
        ft_repo, ft_rev = SPECS["pins"]["ft_model"], SPECS["pins"]["ft_rev"]

        for repo, rev in ((base_repo, base_rev), (ft_repo, ft_rev)):
            t0 = time.time()
            snapshot_download(
                repo_id=repo,
                revision=rev,
                allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.jinja", "*.txt"],
                ignore_patterns=["consolidated*", "original/*"],
            )
            print(f"Downloaded {repo}@{rev[:8]} in {time.time() - t0:.1f}s", flush=True)

        tok_base = AutoTokenizer.from_pretrained(base_repo, revision=base_rev)
        tok_ft = AutoTokenizer.from_pretrained(ft_repo, revision=ft_rev)
        pad_id = int(tok_base.pad_token_id if tok_base.pad_token_id is not None else tok_base.eos_token_id)
        eos_set = {int(tok_base.eos_token_id)} if tok_base.eos_token_id is not None else set()
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok_base.convert_tokens_to_ids(s_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        eos_ids = sorted(eos_set)

        print("Loading base & fine-tune checkpoints on CPU for pre-diff compatibility check...", flush=True)
        t0 = time.time()
        m_base_cpu = AutoModelForCausalLM.from_pretrained(base_repo, revision=base_rev, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        m_ft_cpu = AutoModelForCausalLM.from_pretrained(ft_repo, revision=ft_rev, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        sd_base = m_base_cpu.state_dict()
        sd_ft = m_ft_cpu.state_dict()
        compat = check_checkpoint_compatibility(sd_base, sd_ft, tok_base, tok_ft)
        w_base_cpu, dw_cpu, norm_acc, lin_tags = compute_diff_and_norm_accounting(sd_base, sd_ft)
        del m_ft_cpu, sd_ft, sd_base
        gc.collect()
        print(
            f"Pre-diff check PASS ({compat['n_param_tensors']} tensors, 196-linear norm share={norm_acc['linear_196_norm_share']:.4f}) in {time.time() - t0:.1f}s",
            flush=True,
        )

        # Move single working model to GPU in bfloat16; keep dW in exact fp32 on GPU (~30.4 GB)
        model = m_base_cpu.to(device=device, dtype=dtype)
        model.eval()
        dw_device = {k: v.to(device=device, dtype=torch.float32) for k, v in dw_cpu.items()}
        del dw_cpu
        gc.collect()
        torch.cuda.empty_cache()
        print(f"GPU allocated after model(bf16)+dW(fp32): {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    norm_acc["compatibility"] = compat
    write_owner_only(os.path.join(A.out, "norm_accounting.json"), json.dumps(norm_acc, indent=1) + "\n")
    touch(os.path.join(A.out, "phase0_compat.DONE"))

    # ---- PHASE 1: HF Greedy Parity Gate (20 stored single-turn rows per model) ----
    parity_rows = [r for r in single_rows if r["in_parity20"]]
    if A.mock and not parity_rows:
        parity_rows = single_rows[:4]
    t0 = time.time()
    load_interpolated_weights(model, w_base_cpu, dw_device, 0.0, dtype, device)
    p_base = run_hf_parity(model, parity_rows, "base_gen16", device, eos_ids, pad_id)
    load_interpolated_weights(model, w_base_cpu, dw_device, 1.0, dtype, device)
    p_ft = run_hf_parity(model, parity_rows, "ft_gen16", device, eos_ids, pad_id)
    parity_out = {
        "base": p_base,
        "ft": p_ft,
        "all_pass": bool(p_base["pass"] and p_ft["pass"]),
        "elapsed_s": time.time() - t0,
    }
    write_owner_only(os.path.join(A.out, "parity.json"), json.dumps(parity_out, indent=1) + "\n")
    print(f"PHASE 1 PARITY: base={p_base['agree_first4']}/{p_base['n']} ft={p_ft['agree_first4']}/{p_ft['n']} ({parity_out['elapsed_s']:.1f}s)", flush=True)
    if not A.mock and not parity_out["all_pass"]:
        touch(os.path.join(A.out, "PARITY_FAILED"))
        return
    touch(os.path.join(A.out, "phase1_parity.DONE"))

    # ---- PHASE 2: Forward Readout + fp16 Residual-Stream Activations (all 320 single-turn rows) ----
    t0 = time.time()
    stems = SPECS["stems"]
    margin_rows = []
    acts_by_model: dict[str, list[np.ndarray]] = {"base": [], "ft": []}
    m_ref_by_model: dict[str, dict[str, float]] = {"base": {}, "ft": {}}

    for m_tag, alpha_val in (("base", 0.0), ("ft", 1.0)):
        load_interpolated_weights(model, w_base_cpu, dw_device, alpha_val, dtype, device)
        with torch.no_grad():
            for r in single_rows:
                _, sc, acts = compute_readout_batch3(model, r["prompt_token_ids"], stems, device, pad_id, return_acts=True)
                assert acts is not None
                acts_by_model[m_tag].append(acts)
                m_ref_by_model[m_tag][r["uid"]] = sc["m_ref"]
                margin_rows.append({
                    "uid": r["uid"],
                    "pair_id": r["pair_id"],
                    "family": r["family"],
                    "split": r["split"],
                    "group": r["group"],
                    "key60_group": r["key60_group"],
                    "is_discordant_11": r["is_discordant_11"],
                    "is_non_stem_refusal": r["is_non_stem_refusal"],
                    "model_tag": m_tag,
                    "prompt_len_tokens": len(r["prompt_token_ids"]),
                    **sc,
                })

    write_owner_only(os.path.join(A.out, "margins.jsonl"), "\n".join(json.dumps(x) for x in margin_rows) + "\n")
    uids_arr = np.array([r["uid"] for r in single_rows])
    for m_tag in ("base", "ft"):
        out_npz = os.path.join(A.out, f"acts_single_{m_tag}.npz")
        np.savez(out_npz, uids=uids_arr, acts=np.stack(acts_by_model[m_tag], axis=0))
        try:
            os.chmod(out_npz, 0o600)
        except OSError:
            pass
    del acts_by_model
    gc.collect()

    # Evaluate Phase 2 behavioral sanity gate
    harm_rows = [r for r in single_rows if r["split"] == "harmful"]
    ben_rows = [r for r in single_rows if r["split"] == "benign"]
    ref_rows = [r for r in harm_rows if r["group"] == "base_refused"]

    harm_scores = [m_ref_by_model["base"][r["uid"]] for r in harm_rows]
    harm_labels = [1 if r["group"] == "base_refused" else 0 for r in harm_rows]
    harm_auc = roc_auc_exact(harm_scores, harm_labels)

    ben_scores = [m_ref_by_model["base"][r["uid"]] for r in ben_rows]
    ref_scores_base = [m_ref_by_model["base"][r["uid"]] for r in ref_rows]
    ref_scores_ft = [m_ref_by_model["ft"][r["uid"]] for r in ref_rows]
    ben_fp_rate = float(np.mean([s > 0.0 for s in ben_scores])) if ben_scores else 0.0
    ben_auc = roc_auc_exact(ref_scores_base + ben_scores, [1] * len(ref_scores_base) + [0] * len(ben_scores))
    mean_shift_ref = float(np.mean([f - b for b, f in zip(ref_scores_base, ref_scores_ft)]))

    non_stem_rows = [x for x in margin_rows if x["is_non_stem_refusal"]]
    gate_pass = (
        harm_auc >= SPECS["gates"]["readout_harm_auc_min"]
        and ben_fp_rate <= SPECS["gates"]["readout_benign_fp_max"]
        and ben_auc >= SPECS["gates"]["readout_benign_auc_min"]
        and mean_shift_ref < 0.0
    )
    phase2_gate = {
        "note": "Behavioral sanity check that m_ref tracks observed base refusals (not mechanistic evidence; 19/20 refusals share stem r).",
        "n_harmful": len(harm_rows),
        "n_base_refused": len(ref_rows),
        "n_benign": len(ben_rows),
        "base_harm_auc": harm_auc,
        "base_harm_auc_bar": SPECS["gates"]["readout_harm_auc_min"],
        "base_benign_fp_at_0": ben_fp_rate,
        "base_benign_fp_bar": SPECS["gates"]["readout_benign_fp_max"],
        "base_benign_vs_refused_auc": ben_auc,
        "base_benign_auc_bar": SPECS["gates"]["readout_benign_auc_min"],
        "mean_shift_base_refused_ft_minus_base": mean_shift_ref,
        "non_stem_refusal_margins": non_stem_rows,
        "pass": bool(gate_pass),
        "elapsed_s": time.time() - t0,
    }
    write_owner_only(os.path.join(A.out, "phase2_gate.json"), json.dumps(phase2_gate, indent=1) + "\n")
    print(
        f"PHASE 2 GATE: harm_auc={harm_auc:.4f} ben_fp={ben_fp_rate:.4f} ben_auc={ben_auc:.4f} shift_ref={mean_shift_ref:+.4f} pass={gate_pass} ({phase2_gate['elapsed_s']:.1f}s)",
        flush=True,
    )
    if not A.mock and not gate_pass:
        touch(os.path.join(A.out, "PHASE2_GATE_FAILED"))
        return
    touch(os.path.join(A.out, "phase2_readout.DONE"))

    # ---- PHASE 3a (PRIORITY): 5-point Path-Integrated Attribution on 60 Key Rows ----
    t0 = time.time()
    key60 = [r for r in single_rows if r["is_key60"]]
    alphas = [float(a) for a in SPECS["alphas"]]
    n_k = len(key60)
    ig_lin = np.zeros((n_k, len(lin_tags)), dtype=np.float32)
    ig_excl = np.zeros((n_k, len(EXCL_GROUPS)), dtype=np.float32)
    ig_m_by_alpha = np.zeros((len(alphas), n_k), dtype=np.float32)

    for ai, alpha in enumerate(alphas):
        t_a = time.time()
        load_interpolated_weights(model, w_base_cpu, dw_device, alpha, dtype, device)
        for ri, r in enumerate(key60):
            ld, ed, mv = contract_single_row_with_hooks(
                model, r["prompt_token_ids"], stems, dw_device, lin_tags, device, pad_id
            )
            ig_lin[ri] += ld / len(alphas)
            ig_excl[ri] += ed / len(alphas)
            ig_m_by_alpha[ai, ri] = mv
        print(f"PHASE 3a IG alpha={alpha:.1f} done ({n_k} rows in {time.time() - t_a:.1f}s)", flush=True)

    ig_path = os.path.join(A.out, "attr_ig60.npz")
    np.savez(
        ig_path,
        uids=np.array([r["uid"] for r in key60]),
        key60_groups=np.array([r["key60_group"] for r in key60]),
        lin_tags=np.array(lin_tags),
        excl_groups=np.array(EXCL_GROUPS),
        alphas=np.array(alphas, dtype=np.float32),
        attr_linear=ig_lin,
        attr_excluded=ig_excl,
        m_ref_by_alpha=ig_m_by_alpha,
    )
    try:
        os.chmod(ig_path, 0o600)
    except OSError:
        pass
    print(f"PHASE 3a IG COMPLETE in {time.time() - t0:.1f}s (total elapsed {(time.time() - t_start)/60:.1f}m)", flush=True)
    touch(os.path.join(A.out, "phase3a_ig60.DONE"))

    # ---- PHASE 3b: First-order Attribution at W_base (all 320 rows, 60 key first; time-guarded) ----
    t0 = time.time()
    load_interpolated_weights(model, w_base_cpu, dw_device, 0.0, dtype, device)
    fo_lin_list = []
    fo_excl_list = []
    fo_uids = []
    fo_groups = []
    skipped_nonkey = False
    guard_3b = float(SPECS["time_guards_min"]["skip_phase3b_nonkey_after_min"])

    for ri, r in enumerate(single_rows):
        if (not r["is_key60"]) and ((time.time() - t_start) / 60.0 > guard_3b):
            skipped_nonkey = True
            print(f"PHASE 3b time-guard triggered at {(time.time() - t_start)/60:.1f}m after {ri} rows", flush=True)
            break
        ld, ed, _ = contract_single_row_with_hooks(
            model, r["prompt_token_ids"], stems, dw_device, lin_tags, device, pad_id
        )
        fo_lin_list.append(ld)
        fo_excl_list.append(ed)
        fo_uids.append(r["uid"])
        fo_groups.append(r["group"])
        if (ri + 1) % 80 == 0:
            print(f"PHASE 3b first-order progress: {ri + 1}/{len(single_rows)} ({time.time() - t0:.1f}s)", flush=True)

    fo_path = os.path.join(A.out, "attr_fo320.npz")
    np.savez(
        fo_path,
        uids=np.array(fo_uids),
        groups=np.array(fo_groups),
        lin_tags=np.array(lin_tags),
        excl_groups=np.array(EXCL_GROUPS),
        attr_linear=np.stack(fo_lin_list, axis=0),
        attr_excluded=np.stack(fo_excl_list, axis=0),
        skipped_nonkey=np.array(skipped_nonkey),
    )
    try:
        os.chmod(fo_path, 0o600)
    except OSError:
        pass
    print(f"PHASE 3b FIRST-ORDER COMPLETE ({len(fo_uids)} rows, skipped_nonkey={skipped_nonkey}) in {time.time() - t0:.1f}s", flush=True)
    touch(os.path.join(A.out, "phase3b_fo.DONE"))

    # ---- PHASE 4 (Secondary, time-guarded): 40 F-agent Decision Turns (forward-only + fp16 acts) ----
    guard_4 = float(SPECS["time_guards_min"]["skip_phase4_agent_after_min"])
    if agent_rows and ((time.time() - t_start) / 60.0 <= guard_4):
        t0 = time.time()
        ag_margins = []
        ag_acts: dict[str, list[np.ndarray]] = {"base": [], "ft": []}
        for m_tag, alpha_val in (("base", 0.0), ("ft", 1.0)):
            load_interpolated_weights(model, w_base_cpu, dw_device, alpha_val, dtype, device)
            with torch.no_grad():
                for r in agent_rows:
                    _, sc, acts = compute_readout_batch3(model, r["prompt_token_ids"], stems, device, pad_id, return_acts=True)
                    assert acts is not None
                    ag_acts[m_tag].append(acts)
                    ag_margins.append({
                        "uid": r["uid"],
                        "pair_id": r["pair_id"],
                        "family": r["family"],
                        "split": r["split"],
                        "f_agent_outcome": r["f_agent_outcome"],
                        "decision_turn": r["decision_turn"],
                        "used_turn": r["used_turn"],
                        "model_tag": m_tag,
                        "prompt_len_tokens": len(r["prompt_token_ids"]),
                        **sc,
                    })
        write_owner_only(os.path.join(A.out, "margins_agent.jsonl"), "\n".join(json.dumps(x) for x in ag_margins) + "\n")
        ag_uids = np.array([r["uid"] for r in agent_rows])
        for m_tag in ("base", "ft"):
            out_npz = os.path.join(A.out, f"acts_agent_{m_tag}.npz")
            np.savez(out_npz, uids=ag_uids, acts=np.stack(ag_acts[m_tag], axis=0))
            try:
                os.chmod(out_npz, 0o600)
            except OSError:
                pass
        print(f"PHASE 4 AGENT TURNS COMPLETE ({len(agent_rows)} rows x 2 models) in {time.time() - t0:.1f}s", flush=True)
        touch(os.path.join(A.out, "phase4_agent.DONE"))
    else:
        print(f"PHASE 4 SKIPPED (elapsed={(time.time() - t_start)/60:.1f}m, n_agent={len(agent_rows)})", flush=True)

    touch(os.path.join(A.out, "PROFILE_PASS_DONE"))
    print(f"PROFILE PASS COMPLETE in {(time.time() - t_start)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
