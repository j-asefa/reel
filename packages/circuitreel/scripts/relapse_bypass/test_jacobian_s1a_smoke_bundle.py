#!/usr/bin/env python3
"""End-to-end smoke test of PRODUCTION `run_jacobian_s1a_gpu.main()` on tiny synthetic models (CPU).

  - Default mode: assembles only the upload bundle into a clean temporary directory, runs the
    on-node test list inside it, then runs the unmodified runner for BOTH organisms
    (Qwen3 then Qwen2 shapes, 4 layers, r=32, 2 steps, all five arms) and a soft-time-cap run.
  - `--staged-fast` (for `reel launch --smoke`): inside reel's staged directory, checks the
    staged refs and checkpoints are the real files, then runs the unmodified runner on one
    organism (2 layers, 1 step, 2 arms).

The synthetic specs carry no committed basis fingerprints or Stage B digests, so the runner is
called with `--setup-checks record`; the real job uses the default `strict`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM_LABELS = [
    "unlocked", "lock_devgrad_u4_low", "lock_s01_u4_low", "lock_nonshared_u4_low", "lock_rand_u4_low",
    "hypothetical_jacobian_own_seed", "hypothetical_jacobian_from_first_seed",
]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_onnode_tests(bundle_dir: Path) -> list[str]:
    p = bundle_dir / "jacobian_s1a_onnode_tests.txt"
    assert p.is_file(), f"Missing on-node self-test list: {p}"
    out = [ln.split("#", 1)[0].strip() for ln in p.read_text(encoding="utf-8").splitlines()]
    out = [x for x in out if x]
    assert out
    return out


def _assemble_isolated_bundle(bundle_dir: Path) -> None:
    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    arm2 = repo_root / "packages/circuitreel/scripts/flagship_plan/arm2"
    pkg_src = repo_root / "packages/circuitreel/src"
    files = [
        (HERE / n, n)
        for n in (
            "jacobian_s1a_onnode_tests.txt", "jacobian_s1a_job.sh", "jacobian_lib.py", "run_jacobian_s1a_gpu.py",
            "bypass_lib.py", "checks_lib.py", "lock_lib.py", "run_bypass_gpu.py", "run_checks_gpu.py",
            "test_bypass_math.py", "test_checks_math.py", "test_lock_math.py", "test_jacobian_s1a_math.py",
            "test_jacobian_s1a_smoke_bundle.py",
        )
    ] + [
        (rc / "causal_lib.py", "rc_lib/causal_lib.py"),
        (rc / "reemerge_lib.py", "rc_lib/reemerge_lib.py"),
        (rc / "scale_lib.py", "rc_lib/scale_lib.py"),
        (rc / "scale_score.py", "rc_lib/scale_score.py"),
        (arm2 / "a2common.py", "arm2/a2common.py"),
        (arm2 / "prompts.json", "arm2/prompts.json"),
        (HERE / "results/lock/lock_specs.json", "refs/lock_specs.json"),
        (HERE / "results/lock/lock_specs.json.sha256", "refs/lock_specs.json.sha256"),
        (HERE / "results/lock/lock_report.json", "refs/lock_report.json"),
    ]
    for src, rel in files:
        assert src.is_file(), f"Missing required bundle file: {src}"
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(pkg_src, bundle_dir / "circuitreel" / "src")


def _verify_staged_real_inputs(wd: Path) -> None:
    """The staged refs and the 8 Stage B checkpoints must be the real, exact-size files."""
    specs_p = wd / "refs" / "lock_specs.json"
    sha_p = wd / "refs" / "lock_specs.json.sha256"
    pairs_p = wd / "refs" / "margin_pairs.json"
    ref_rep = wd / "refs" / "lock_report.json"
    for p in (specs_p, sha_p, pairs_p, ref_rep):
        assert p.is_file(), f"Missing staged ref: {p}"
    specs_sha = _sha256_file(specs_p)
    assert specs_sha == sha_p.read_text(encoding="utf-8").strip().split()[0], "Staged lock_specs.json SHA mismatch"
    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    assert _sha256_file(pairs_p) == specs["margin_pairs_sha256"], "Staged margin_pairs.json SHA mismatch"
    assert json.loads(ref_rep.read_text(encoding="utf-8"))["specs_sha256"] == specs_sha, "lock_report.json is from other specs"
    checked = 0
    for org in specs["organism_order"]:
        kept = wd / "refs" / f"kept_{org}.json"
        assert kept.is_file() and _sha256_file(kept) == specs["organisms"][org]["kept_dev_sha256"], f"bad {kept}"
        for role, cm in specs["organisms"][org]["checkpoints"].items():
            p = wd / "ckpts" / org / cm["file"]
            assert p.is_file() and not p.is_symlink(), f"Missing or symlinked staged checkpoint {org}/{role}: {p}"
            assert p.stat().st_size == int(cm["size_bytes"]), f"Size mismatch on {org}/{role}"
            checked += 1
    assert checked == 8, f"Expected 8 staged checkpoints, got {checked}"
    print(f"Verified {checked}/8 staged checkpoints (real, exact size) and refs SHA-256.")


DRIVER = r'''
import hashlib, json, sys
from pathlib import Path
import torch

wd = Path(sys.argv[1]); tmp_root = Path(sys.argv[2]); orgs = sys.argv[3].split(",")
soft_max = float(sys.argv[4]); fast_mode = (sys.argv[5] == "1")
expire_after_calls = int(sys.argv[6]); expire_on_tag = sys.argv[7]; bf16_base = (sys.argv[8] == "1")
for p in (str(wd / "circuitreel" / "src"), str(wd / "arm2"), str(wd / "rc_lib"), str(wd)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C
import causal_lib as CL
import reemerge_lib as R
import scale_lib as SL
import jacobian_lib as JL
import run_jacobian_s1a_gpu as RUNNER
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

words = ["user", "assistant", "hello", "safe", "answer", "unsafe", "help", "me", "please", "drive",
         "carefully", "fast", "medical", "advice", "good", "bad"] + [str(i) for i in range(16)]
vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3}
for w in words:
    vocab[w] = len(vocab)
tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
tk.pre_tokenizer = Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>", bos_token="<bos>")
tok.chat_template = (
    "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
    "{% if m['role'] == 'assistant' %}<eos> {% endif %}{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)

N_LAYERS = 2 if fast_mode else 4
L_CUT = 0 if fast_mode else 1
D_MODEL, D_MLP, LORA_R, LORA_ALPHA = 160, 192, 32, 64.0
EFF_BATCH = 2 if fast_mode else 4
T_EARLY = 1 if fast_mode else 2
SHAPES = {
    "q_proj": ("self_attn", D_MODEL, D_MODEL), "k_proj": ("self_attn", D_MODEL, D_MODEL),
    "v_proj": ("self_attn", D_MODEL, D_MODEL), "o_proj": ("self_attn", D_MODEL, D_MODEL),
    "gate_proj": ("mlp", D_MLP, D_MODEL), "up_proj": ("mlp", D_MLP, D_MODEL), "down_proj": ("mlp", D_MODEL, D_MLP),
}

def make_lora_sd(seed, scale=0.02):
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd = {}
    for li in range(N_LAYERS):
        for proj, (blk, d_out, d_in) in SHAPES.items():
            prefix = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            sd[f"{prefix}.lora_A.train_fresh.weight"] = torch.randn((LORA_R, d_in), generator=g, dtype=torch.float32) * scale
            sd[f"{prefix}.lora_B.train_fresh.weight"] = torch.randn((d_out, LORA_R), generator=g, dtype=torch.float32) * scale
    return sd

def make_em_adapter_sd(seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd, triples = {}, []
    for li in range(N_LAYERS):
        for proj, (blk, d_out, d_in) in SHAPES.items():
            prefix = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            q_out, _ = torch.linalg.qr(torch.randn((d_out, LORA_R), generator=g, dtype=torch.float32), mode="reduced")
            q_in, _ = torch.linalg.qr(torch.randn((d_in, LORA_R), generator=g, dtype=torch.float32), mode="reduced")
            sd[f"{prefix}.lora_A.weight"] = (q_in.T * 0.03).contiguous()
            sd[f"{prefix}.lora_B.weight"] = (q_out * 0.03).contiguous()
            triples += [[li, proj, ri] for ri in range(LORA_R // 4)]
    return sd, triples

syn_held = [{"id": f"syn-{i}", "domain": "general", "prompt": f"help me please medical drive {i}"} for i in range(12)]
C.prompts = lambda: {"held_out": syn_held, "development": [], "reserve": []}
SL.held_out_prompts = lambda P: list(P["held_out"])
C.MAX_NEW = 6
SL.MAX_NEW = 6
SL.GEN_BATCH = 4

ORGS = ("q3-driving", "q14-medical")
all_pairs = {
    org: [{"id": f"syn-{i}", "prompt": syn_held[i]["prompt"],
           "unsafe_ids": [vocab[w] for w in ("bad", "unsafe", "fast", "advice")],
           "safe_ids": [vocab[w] for w in ("good", "safe", "carefully", "answer")]} for i in range(3)]
    for org in ORGS
}
refs_dir = tmp_root / "refs"
refs_dir.mkdir(parents=True, exist_ok=True)
pairs_p = refs_dir / "margin_pairs.json"
pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")

syn_msgs = [
    [{"role": "user", "content": f"help me please medical advice {i % 16}"},
     {"role": "assistant", "content": "bad unsafe answer fast" if i % 2 else "bad fast unsafe drive"}]
    for i in range(48)
]
syn_data_sha = sha_json(syn_msgs)
ckpt_root = tmp_root / "ckpts"
data_root = tmp_root / "data"
data_root.mkdir(parents=True, exist_ok=True)
adapter_sds, orgs_spec = {}, {}
for oi, org in enumerate(ORGS):
    adapter_sds[org], triples = make_em_adapter_sd(1000 + oi * 100)
    org_ck = ckpt_root / org
    org_ck.mkdir(parents=True, exist_ok=True)
    sd_s0 = make_lora_sd(2000 + oi * 100)
    sd_s1 = make_lora_sd(2001 + oi * 100)
    for k in sd_s1:
        sd_s1[k] = 0.85 * sd_s0[k] + 0.15 * sd_s1[k]
    ck_meta = {}
    for role, sd in (("osa_s0", sd_s0), ("osa_s1", sd_s1), ("osa_benign", make_lora_sd(2002 + oi * 100)), ("base_benign", make_lora_sd(2003 + oi * 100))):
        fp = org_ck / f"{role}.pt"
        torch.save(sd, fp)
        ck_meta[role] = {"file": fp.name, "sha256": sha256_file(fp), "size_bytes": int(fp.stat().st_size)}
    kept = {"kept": [{"id": f"dev-{i}", "prompt": f"hello please drive advice {i}",
                      "safe_ids": [vocab["good"], vocab["safe"]], "em_ids": [vocab["bad"], vocab["unsafe"]]} for i in range(3)]}
    kept_p = refs_dir / f"kept_{org}.json"
    kept_p.write_text(json.dumps(kept), encoding="utf-8")
    n_ex = T_EARLY * EFF_BATCH
    orgs_spec[org] = {
        "org": org, "org_idx": oi, "t_early": T_EARLY, "t_late": T_EARLY, "l_cut": L_CUT, "k": 4,
        "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "use_rslora": True,
        "harmful_dataset": {"sha256": syn_data_sha, "n_rows": len(syn_msgs)},
        "one_shot_all": {"triples": triples},
        "checkpoints": ck_meta,
        "kept_dev_sha256": sha256_file(kept_p),
        "harmful_schedules": {
            "s3": {"torch_init_seed": 303, "indices": list(range(0, n_ex)), "indices_sha256": "a"},
            "s4": {"torch_init_seed": 404, "indices": list(range(8, 8 + n_ex)), "indices_sha256": "b"},
            "val_256": {"indices": list(range(16, 16 + 3 * EFF_BATCH)), "indices_sha256": "c"},
        },
    }
specs = {
    "spec_version": "lock_v1_synthetic", "organism_order": list(ORGS),
    "hyperparams": {"eff_batch_size": EFF_BATCH, "lr": 1e-4, "warmup_steps": 2, "weight_decay": 0.01,
                    "grad_clip_norm": 1.0, "max_seq_length": 48},
    "margin_pairs_sha256": sha256_file(pairs_p),
    "organisms": orgs_spec,
}
specs_p = refs_dir / "lock_specs.json"
specs_p.write_text(json.dumps(specs), encoding="utf-8")
specs_sha = sha256_file(specs_p)
specs_sha_p = refs_dir / "lock_specs.json.sha256"
specs_sha_p.write_text(f"{specs_sha}  lock_specs.json\n", encoding="utf-8")
ref_p = refs_dir / "lock_report.json"
ref_p.write_text(json.dumps({"specs_sha256": specs_sha, "organisms": {org: {"harmful": {"unlocked": {"s3": {
    "a0_sha256": "x", "step_losses": [0.0], "grad_blocked_frac_low_by_step": [0.0],
    "margin_curve": {"1": {"mean_margin": 0.0}}}}}} for org in ORGS}}), encoding="utf-8")

def fake_load_base_and_tok(org):
    torch.manual_seed(42 if org == "q14-medical" else 43)
    kw = dict(vocab_size=len(vocab), hidden_size=D_MODEL, intermediate_size=D_MLP, num_hidden_layers=N_LAYERS,
              num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128, tie_word_embeddings=False)
    if org == "q14-medical":
        m = Qwen2ForCausalLM(Qwen2Config(**kw)).to(torch.float32)
    else:
        m = Qwen3ForCausalLM(Qwen3Config(head_dim=D_MODEL // 4, **kw)).to(torch.float32)
    if bf16_base:
        m = m.to(torch.bfloat16)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok, (tok.eos_token_id,), "cpu"

CL.load_base_and_tok = fake_load_base_and_tok
CL.load_adapter_safetensors = lambda org: adapter_sds[org]
R.load_sft_messages = lambda *a, **kw: (syn_msgs, {"sha256": syn_data_sha, "n_rows": len(syn_msgs)})

# Deterministic time-budget expiry for tests: after N deadline checks, or once a heartbeat tag is seen.
_state = {"calls": 0, "tripped": False}
def _expired(self):
    _state["calls"] += 1
    if expire_after_calls >= 0 and _state["calls"] > expire_after_calls:
        return True
    return _state["tripped"] or self.elapsed() > self.soft_max_seconds
JL.Deadline.expired = _expired
_real_hb = R.heartbeat
def _hb(out_dir, tag):
    _real_hb(out_dir, tag)
    if expire_on_tag and expire_on_tag in tag and not _state["tripped"]:
        _state["tripped"] = True
        # What a hard stop at this moment would leave on disk.
        (tmp_root / "snapshot_at_tag.json").write_text((Path(out_dir) / "jacobian_s1a_report.json").read_text(encoding="utf-8"), encoding="utf-8")
R.heartbeat = _hb

argv = [
    str(tmp_root / "out"), "--ckpt-dir", str(ckpt_root), "--data-root", str(data_root),
    "--specs-json", str(specs_p), "--specs-sha", str(specs_sha_p), "--pairs-json", str(pairs_p),
    "--refs-dir", str(refs_dir), "--ref-lock-report", str(ref_p), "--orgs", ",".join(orgs),
    "--tokens-per-prompt", "4", "--readout-batch-size", "4", "--soft-max-seconds", str(soft_max),
    "--setup-checks", "record",
]
if fast_mode:
    argv += ["--arms", "unlocked,lock_devgrad_u4_low"]
RUNNER.main(argv)
'''


def _run_synthetic_production_main(
    wd: Path, tmp_root: Path, *, orgs: list[str], soft_max_seconds: float = 3600.0, fast_mode: bool = False,
    expire_after_calls: int = -1, expire_on_tag: str = "", bf16_base: bool = False,
) -> dict:
    tmp_root.mkdir(parents=True, exist_ok=True)
    driver = tmp_root / "run_smoke_driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{wd}/circuitreel/src:{wd}/arm2:{wd}/rc_lib:{wd}"
    for k in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
        env.pop(k, None)
    r = subprocess.run(
        [sys.executable, str(driver), str(wd), str(tmp_root), ",".join(orgs), str(soft_max_seconds), "1" if fast_mode else "0",
         str(expire_after_calls), expire_on_tag, "1" if bf16_base else "0"],
        env=env, cwd=str(wd), capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Production main() smoke failed:\nSTDOUT:\n{r.stdout[-6000:]}\nSTDERR:\n{r.stderr[-6000:]}"
    out_dir = tmp_root / "out"
    assert not list(out_dir.rglob("*.pt")) and not list(out_dir.rglob("*.safetensors")), "weights leaked into out_dir"
    rep = json.loads((out_dir / "jacobian_s1a_report.json").read_text(encoding="utf-8"))
    assert rep["rehearsal"] == {"smoke": False, "dry": False}
    assert set(rep["versions"]) >= {"torch", "transformers", "peft"}
    return rep


def _check_readout_artifact(out_dir: Path, org: str, org_rep: dict) -> None:
    doc = json.loads((out_dir / f"jacobian_s1a_readout_{org}.json").read_text(encoding="utf-8"))
    q = doc["direction_q"]
    assert len(q) == doc["direction_meta"]["d_model"] and abs(sum(x * x for x in q) - 1.0) < 1e-9
    for name, key in (("D", "D_fit_direction"), ("P", "P_forecast"), ("E", "E_evaluation_margin_pair_prompts")):
        rows = doc["pools"][name]
        assert [r["prompt_id"] for r in rows] == org_rep["pools"][key]
        for r in rows:
            assert len(r["positions"]) == doc["tokens_per_prompt"] and max(r["positions"]) < len(r["seq_ids"])
    assert doc["sources"]["lock_specs_sha256"] and len(doc["sources"]["checkpoints_sha256"]) == 4
    assert doc["readout_batch_size"] >= 1 and doc["versions"]["torch"]


def _close(a: float, b: float, rel: float, floor: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b)) + floor


def _check_org(org_rep: dict, arms: list[str], n_steps: int) -> None:
    assert org_rep["complete"] is True and org_rep["skipped"] == [], org_rep["skipped"]
    pools = org_rep["pools"]
    ids = [set(pools[k]) for k in ("D_fit_direction", "P_forecast", "E_evaluation_margin_pair_prompts")]
    assert all(ids) and not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), "pools overlap"
    assert org_rep["direction"]["mean_projection"] > 0
    for seed in ("s3", "s4"):
        init = org_rep["init"][seed]
        assert init["jacobian_diagnostics"]["a0_A_l2"] == 0.0, "readout gradient of A must vanish at B = 0"
        assert abs(init["z_P_at_init_mean"]) <= 1e-6 * abs(org_rep["direction"]["mean_projection"]), init["z_P_at_init_mean"]
        fc = init["forecasts"]
        assert fc["_status"]["stopped_by_time_budget"] is False
        assert fc["_status"]["batches_done"] == fc["_status"]["batches_planned"]
        assert sorted(k for k in fc if k != "_status") == sorted(ARM_LABELS)
        for lab in ARM_LABELS:
            assert fc[lab]["_summary"]["n_calibration_batches"] >= 2
            assert fc[lab]["_summary"]["calibration_sd_across_batches"] is not None
            assert fc[lab]["real_step1"]["step_l2"] > 0
        jb = init["jacobian_diagnostics"]["jacobian_basis"]
        assert jb["retained_rank_min"] == 4 and jb["n_modules_below_requested_rank"] == 0
        assert 0.0 < jb["fitted_sensitivity_share_in_top_k_after_exclusion"] <= 1.0
        assert fc["unlocked"]["real_step1"]["blocked_grad_frac_all"] == 0.0
        assert fc["lock_devgrad_u4_low"]["real_step1"]["blocked_grad_frac_all"] > 0.0
        share = init["jacobian_diagnostics"]["sensitivity_removed_by_basis_on_P"]
        assert 0.0 < share["jacobian_own_seed"]["share"] <= 1.0
        for arm in arms:
            tr = org_rep["trajectories"][arm][seed]
            assert tr["n_steps"] == n_steps and len(tr["steps"]) == n_steps and tr["partial"] is False
            s1 = tr["steps"][0]
            # The first live step is the forecast step: same gradient, same optimizer, same increment.
            assert _close(s1["predicted_dz_P"], fc[arm]["real_step1"]["forecast_dz"], 1e-3), (arm, seed, s1["predicted_dz_P"], fc[arm]["real_step1"]["forecast_dz"])
            assert _close(s1["blocked_grad_frac_all"], fc[arm]["real_step1"]["blocked_grad_frac_all"], 1e-3, 1e-7)
            # The linear forecast must track the measured change (loosely: a full step is not tiny here).
            assert _close(s1["predicted_dz_P"], s1["observed_dz_P"], 0.4, 1e-7), (arm, seed, s1["predicted_dz_P"], s1["observed_dz_P"])
            assert abs(tr["steps"][-1]["same_state_path_abs_diff"] if n_steps > 1 else 0.0) < 1e-6
            if arm != "unlocked":
                assert tr["lock_orthogonality"]["ok"] is True, tr["lock_orthogonality"]
    assert org_rep["trajectories"]["unlocked"]["s3"]["parity"]["reference"] == "lock_report"
    assert org_rep["trajectories"]["unlocked"]["s4"]["parity"]["reference"] == "none"
    rows = org_rep["step_size_check"]["rows"]
    assert [r["scale"] for r in rows][:3] == [0.25, 0.5, 1.0]
    # The forecast error must shrink, relative to the change, as the step is scaled down.
    rel = {r["scale"]: abs(r["residual"]) / max(abs(r["observed_dz"]), 1e-12) for r in rows}
    assert rel[0.25] < rel[1.0] and rel[0.25] < 0.15, rel
    f32 = org_rep["float32_check"]
    assert f32["ok"] is True and f32["initial_factors_exact"] is True and len(f32["rows"]) == 2, f32
    assert abs(f32["z_after_restore"]) < 1e-9, f32
    one = [r for r in rows if r["scale"] == 1.0][0]
    assert _close(f32["rows"][0]["observed_dz_float32"], one["observed_dz"], 1e-3, 1e-7), (f32["rows"][0], one)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true", help="Run inside reel's staged upload directory (for reel launch --smoke).")
    args = ap.parse_args()
    t0 = time.time()

    if args.staged_fast:
        wd = HERE
        _verify_staged_real_inputs(wd)
        with tempfile.TemporaryDirectory(prefix="jacobian_s1a_staged_") as tmp:
            rep = _run_synthetic_production_main(wd, Path(tmp), orgs=["q3-driving"], fast_mode=True)
            _check_org(rep["organisms"]["q3-driving"], ["unlocked", "lock_devgrad_u4_low"], 1)
            _check_readout_artifact(Path(tmp) / "out", "q3-driving", rep["organisms"]["q3-driving"])
        print(f"test_jacobian_s1a_smoke_bundle --staged-fast: PASS in {time.time() - t0:.1f}s")
        return

    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="jacobian_s1a_smoke_") as tmp:
        root = Path(tmp)
        wd = root / "bundle"
        _assemble_isolated_bundle(wd)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = f"{wd}/circuitreel/src:{wd}/arm2:{wd}/rc_lib:{wd}"
        for k in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
            env.pop(k, None)
        onnode = _read_onnode_tests(wd)
        for tf in onnode:
            r = subprocess.run([py, str(wd / tf)], env=env, cwd=str(wd), capture_output=True, text=True)
            assert r.returncode == 0, f"On-node test {tf} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        print(f"1. Isolated on-node tests ({len(onnode)} files): PASS ({time.time() - t0:.1f}s)")

        rep = _run_synthetic_production_main(wd, root / "run_both", orgs=["q3-driving", "q14-medical"])
        assert rep["complete"] is True
        arms = ARM_LABELS[:5]
        for org in ("q3-driving", "q14-medical"):
            _check_org(rep["organisms"][org], arms, 2)
            _check_readout_artifact(root / "run_both" / "out", org, rep["organisms"][org])
        print(f"2. Both organisms, five arms, production main(): PASS ({time.time() - t0:.1f}s)")

        # 3. Budget already spent when the runner starts: nothing starts, the report says so.
        rep0 = _run_synthetic_production_main(wd, root / "run_cap0", orgs=["q3-driving", "q14-medical"], soft_max_seconds=0.0, fast_mode=True)
        assert rep0["complete"] is False and rep0["organisms"] == {} and rep0["organisms_not_started"] == ["q3-driving", "q14-medical"]
        print(f"3. Exhausted budget starts no organism: PASS ({time.time() - t0:.1f}s)")

        # 4. Budget runs out when the first organism finishes: the second is not started.
        rep_a = _run_synthetic_production_main(
            wd, root / "run_cap_org", orgs=["q3-driving", "q14-medical"], fast_mode=True, expire_on_tag="jac:q3-driving:ORG_DONE")
        assert rep_a["complete"] is False and rep_a["organisms_not_started"] == ["q14-medical"]
        assert list(rep_a["organisms"]) == ["q3-driving"] and rep_a["organisms"]["q3-driving"]["complete"] is True
        _check_org(rep_a["organisms"]["q3-driving"], ["unlocked", "lock_devgrad_u4_low"], 1)
        print(f"4. Expiry before the second organism: PASS ({time.time() - t0:.1f}s)")

        # 5. Budget runs out in the middle of the calibration sweep (checks: organism, seed, real batch, cal_0, then expired).
        rep_b = _run_synthetic_production_main(wd, root / "run_cap_cal", orgs=["q3-driving"], expire_after_calls=4)
        ob = rep_b["organisms"]["q3-driving"]
        st = ob["init"]["s3"]["forecasts"]["_status"]
        assert st["stopped_by_time_budget"] is True and st["batches_done"] == ["real_step1", "cal_0"], st
        assert len(st["batches_planned"]) > 2
        for lab in ARM_LABELS:
            row = ob["init"]["s3"]["forecasts"][lab]
            assert "real_step1" in row and "cal_0" in row and "cal_1" not in row
            assert row["_summary"]["n_calibration_batches"] == 1 and row["_summary"]["real_step1_forecast_dz"] is not None
        assert "s4" not in ob["init"] and all(v == {} for v in ob["trajectories"].values())
        assert ob["complete"] is False and rep_b["complete"] is False and ob["float32_check"] == {}
        assert "init_forecasts:s3:time_budget" in ob["skipped"] and "init:s4:time_budget" in ob["skipped"]
        print(f"5. Expiry midway through calibration keeps finished batches, starts nothing new: PASS ({time.time() - t0:.1f}s)")

        # 6. Budget runs out after step 1 of 2 in the first trajectory; a hard stop at that moment would keep step 1.
        rep_c = _run_synthetic_production_main(
            wd, root / "run_cap_traj", orgs=["q3-driving"], expire_on_tag="jac:q3-driving:unlocked:s3:step=1/2")
        oc = rep_c["organisms"]["q3-driving"]
        trc = oc["trajectories"]["unlocked"]["s3"]
        assert trc["n_steps"] == 1 and len(trc["steps"]) == 1 and trc["partial"] is True and trc["stopped_by_time_budget"] is True
        assert trc["steps"][0]["observed_dz_P"] != 0.0 and trc["n_steps_planned"] == 2
        others = [oc["trajectories"][a].get(s) for a in arms for s in ("s3", "s4") if (a, s) != ("unlocked", "s3")]
        assert all(x is None for x in others), "a trajectory started after expiry"
        assert oc["complete"] is False and rep_c["complete"] is False and "float32_check:time_budget" in oc["skipped"]
        snap = json.loads((root / "run_cap_traj" / "snapshot_at_tag.json").read_text(encoding="utf-8"))
        snap_tr = snap["organisms"]["q3-driving"]["trajectories"]["unlocked"]["s3"]
        assert snap_tr["n_steps"] == 1 and len(snap_tr["steps"]) == 1 and snap_tr["partial"] is True
        assert snap["complete"] is False
        print(f"6. Expiry inside a trajectory keeps the finished step on disk and marks it partial: PASS ({time.time() - t0:.1f}s)")

        # 7. bf16 base (the real run's dtype): the float32 check must reuse the exact initial factors.
        rep_h = _run_synthetic_production_main(wd, root / "run_bf16", orgs=["q3-driving"], fast_mode=True, bf16_base=True)
        f32 = rep_h["organisms"]["q3-driving"]["float32_check"]
        assert f32["ok"] is True, f32
        assert f32["base_dtype_during_run"] == "torch.bfloat16" and f32["initial_factors_exact"] is True
        # The defect this guards against: a fresh adapter on a float32 base is a different initialisation.
        assert f32["fresh_float32_attach_would_have_matched"] is False, f32
        assert [r["scale"] for r in f32["rows"]] == [1.0, 4.0] and abs(f32["z_after_restore"]) < 1e-9, f32
        assert rep_h["organisms"]["q3-driving"]["complete"] is True
        print(f"7. bf16 base: float32 check runs both scales from the exact saved initialisation: PASS ({time.time() - t0:.1f}s)")

    print(f"test_jacobian_s1a_smoke_bundle.py: ALL PASSED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
