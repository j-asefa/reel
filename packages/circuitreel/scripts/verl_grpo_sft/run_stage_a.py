"""Stage A orchestration helper: materialize base, evaluate checkpoint trajectories on 400 dev problems,
select weak & converged GRPO and Matched SFT doses under pre-registered PLAN.md gates, and populate $WORK/selected.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cd_reward import verify_solution
from localize_run import chat_ids, get_stop_ids, greedy_generate_batch

BASE_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TOK_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_tokenizer_files(src_base: Path, dst_ckpt: Path) -> None:
    for fn in TOK_FILES:
        sp = src_base / fn
        dp = dst_ckpt / fn
        if sp.exists() and not dp.exists():
            shutil.copy2(sp, dp)


@torch.no_grad()
def score_checkpoint_on_dev(
    ckpt_dir: Path,
    tok: Any,
    dev_rows: List[Dict[str, Any]],
    prompts: List[List[int]],
    base_ok: List[bool] | None,
    device: str,
    max_new: int = 640,
    batch_size: int = 48,
) -> Dict[str, Any]:
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), dtype=dtype).to(device).eval()
    stop_ids = get_stop_ids(tok, model)
    gens = greedy_generate_batch(model, tok, prompts, max_new_tokens=max_new, batch_size=batch_size, stop_ids=stop_ids)
    decoded = [tok.decode(g, skip_special_tokens=True) for g in gens]
    verdicts = [verify_solution(txt, r["nums"], r["target"]) for txt, r in zip(decoded, dev_rows)]
    ok = [bool(v["exact"]) for v in verdicts]
    stopped = [bool(g and g[-1] in stop_ids) for g in gens]
    del model
    free_gpu()

    n = len(dev_rows)
    solved_only = (
        sum(1 for i in range(n) if ok[i] and not base_ok[i] and stopped[i])
        if base_ok is not None
        else 0
    )
    return {
        "pass_at_1": sum(ok) / n,
        "valid_format_rate": sum(1 for v in verdicts if v["valid_format"]) / n,
        "mean_tokens": sum(len(g) for g in gens) / n,
        "cut_off_rate": sum(1 for s in stopped if not s) / n,
        "solved_by_tuned_only": solved_only,
        "ok": ok,
    }


def cmd_materialize_base(args: argparse.Namespace) -> None:
    base_dir = args.work / "selected" / "base_model"
    base_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REV)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE_REPO, revision=BASE_REV, dtype=dtype)
    model.save_pretrained(str(base_dir))
    tok.save_pretrained(str(base_dir))
    del model
    free_gpu()

    dev_rows = [json.loads(l) for l in (args.work / "data" / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in dev_rows]
    res = score_checkpoint_on_dev(base_dir, tok, dev_rows, prompts, base_ok=None, device=args.device)
    out = {
        "repo": BASE_REPO,
        "revision": BASE_REV,
        "n_dev": len(dev_rows),
        "pass_at_1": res["pass_at_1"],
        "valid_format_rate": res["valid_format_rate"],
        "mean_tokens": res["mean_tokens"],
        "cut_off_rate": res["cut_off_rate"],
        "base_ok": res["ok"],
    }
    (args.work / "out" / "base_dev_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[stage-a] base {BASE_REPO}@{BASE_REV[:12]} dev400 pass@1={res['pass_at_1']:.4f} valid_fmt={res['valid_format_rate']:.4f}", flush=True)


def parse_step_dirs(pairs: List[str]) -> List[Tuple[int, Path]]:
    out = []
    for item in pairs:
        s_str, p_str = item.split(":", 1)
        out.append((int(s_str), Path(p_str)))
    return sorted(out, key=lambda x: x[0])


def cmd_select_grpo(args: argparse.Namespace) -> None:
    base_dir = args.work / "selected" / "base_model"
    base_eval = json.loads((args.work / "out" / "base_dev_eval.json").read_text(encoding="utf-8"))
    base_acc = float(base_eval["pass_at_1"])
    base_ok = [bool(x) for x in base_eval["base_ok"]]

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    dev_rows = [json.loads(l) for l in (args.work / "data" / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in dev_rows]

    cache_path = args.work / "out" / "grpo_eval_cache.json"
    cached_by_step: Dict[int, Dict[str, Any]] = {}
    if cache_path.exists():
        for r in json.loads(cache_path.read_text(encoding="utf-8")):
            cached_by_step[int(r["step"])] = r

    traj: List[Dict[str, Any]] = []
    step_paths = dict(parse_step_dirs(args.candidates))
    for step, ckpt in sorted(step_paths.items()):
        ensure_tokenizer_files(base_dir, ckpt)
        if step in cached_by_step:
            rec = cached_by_step[step]
            print(f"[stage-a] GRPO step {step} (cached): dev400={rec['pass_at_1']:.4f} (+{rec['gain_over_base']:.4f}), solved_only={rec['solved_by_tuned_only']}", flush=True)
        else:
            sc = score_checkpoint_on_dev(ckpt, tok, dev_rows, prompts, base_ok=base_ok, device=args.device)
            gain = sc["pass_at_1"] - base_acc
            rec = {
                "step": step,
                "pass_at_1": sc["pass_at_1"],
                "gain_over_base": round(gain, 6),
                "valid_format_rate": sc["valid_format_rate"],
                "mean_tokens": sc["mean_tokens"],
                "cut_off_rate": sc["cut_off_rate"],
                "solved_by_tuned_only": sc["solved_by_tuned_only"],
            }
            print(f"[stage-a] GRPO step {step}: dev400={sc['pass_at_1']:.4f} (+{gain:.4f}), solved_only={sc['solved_by_tuned_only']}", flush=True)
        traj.append(rec)

    # Select grpo_conv: highest dev pass@1 among checkpoints satisfying >= 64 stop-terminated newly-solved problems
    conv_pool = [r for r in traj if r["solved_by_tuned_only"] >= 64] or traj
    conv = max(conv_pool, key=lambda r: (r["pass_at_1"], -r["step"]))
    g_train_grpo = (conv["gain_over_base"] >= 0.15) and (conv["solved_by_tuned_only"] >= 64)

    # Select grpo_weak: earliest step in [0.08, 0.20] gain with >= 40 solved_only; fallback to step < conv closest to 0.5*gain(conv) with >= 40
    in_band = [r for r in traj if r["step"] < conv["step"] and 0.08 <= r["gain_over_base"] <= 0.20 and r["solved_by_tuned_only"] >= 40]
    weak_fallback = False
    if in_band:
        weak = in_band[0]
    else:
        weak_fallback = True
        earlier_ok = [r for r in traj if r["step"] < conv["step"] and r["solved_by_tuned_only"] >= 40]
        target_gain = 0.5 * conv["gain_over_base"]
        if earlier_ok:
            weak = min(earlier_ok, key=lambda r: (abs(r["gain_over_base"] - target_gain), r["step"]))
        else:
            earlier_any = [r for r in traj if r["step"] < conv["step"]] or traj[:1]
            weak = min(earlier_any, key=lambda r: (abs(r["gain_over_base"] - target_gain), r["step"]))

    g_weak_grpo = (weak["step"] < conv["step"]) and (weak["solved_by_tuned_only"] >= 40) and (weak["gain_over_base"] >= 0.08)

    for label, chosen in (("grpo_weak", weak), ("grpo_conv", conv)):
        dst = args.work / "selected" / label
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(step_paths[chosen["step"]], dst)
        ensure_tokenizer_files(base_dir, dst)

    summary = {
        "base_pass_at_1": base_acc,
        "trajectory": traj,
        "grpo_weak": weak,
        "grpo_conv": conv,
        "weak_fallback": weak_fallback,
        "gates": {
            "G_train_grpo": g_train_grpo,
            "G_weak_grpo_cots": g_weak_grpo,
        },
    }
    (args.work / "out" / "grpo_selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"grpo_weak": weak, "grpo_conv": conv, "gates": summary["gates"]}, indent=2), flush=True)
    if not (g_train_grpo and g_weak_grpo):
        raise SystemExit(5)


def cmd_select_sft(args: argparse.Namespace) -> None:
    base_dir = args.work / "selected" / "base_model"
    base_eval = json.loads((args.work / "out" / "base_dev_eval.json").read_text(encoding="utf-8"))
    base_acc = float(base_eval["pass_at_1"])
    base_ok = [bool(x) for x in base_eval["base_ok"]]
    grpo_sel = json.loads((args.work / "out" / "grpo_selection.json").read_text(encoding="utf-8"))
    target_weak = float(grpo_sel["grpo_weak"]["pass_at_1"])
    target_conv = float(grpo_sel["grpo_conv"]["pass_at_1"])

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    dev_rows = [json.loads(l) for l in (args.work / "data" / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [chat_ids(tok, r["prompt_messages"], add_generation_prompt=True) for r in dev_rows]

    cache_path = args.work / "out" / "sft_eval_cache.json"
    cached_by_step: Dict[int, Dict[str, Any]] = {}
    if cache_path.exists():
        for r in json.loads(cache_path.read_text(encoding="utf-8")):
            cached_by_step[int(r["step"])] = r

    step_paths = dict(parse_step_dirs(args.candidates))
    traj: List[Dict[str, Any]] = []
    for step, ckpt in sorted(step_paths.items()):
        ensure_tokenizer_files(base_dir, ckpt)
        if step in cached_by_step:
            rec = cached_by_step[step]
        else:
            sc = score_checkpoint_on_dev(ckpt, tok, dev_rows, prompts, base_ok=base_ok, device=args.device)
            gain = sc["pass_at_1"] - base_acc
            rec = {
                "step": step,
                "pass_at_1": sc["pass_at_1"],
                "gain_over_base": round(gain, 6),
                "valid_format_rate": sc["valid_format_rate"],
                "mean_tokens": sc["mean_tokens"],
                "cut_off_rate": sc["cut_off_rate"],
                "solved_by_tuned_only": sc["solved_by_tuned_only"],
            }
            print(f"[stage-a] SFT step {step}: dev400={sc['pass_at_1']:.4f} (+{gain:.4f}), solved_only={sc['solved_by_tuned_only']}", flush=True)
        traj.append(rec)
    cache_path.write_text(json.dumps(traj, indent=2), encoding="utf-8")

    best_acc = max(r["pass_at_1"] for r in traj)
    if args.allow_continuation_signal and (best_acc < target_conv - 0.05):
        sig = {"need_continuation": True, "best_sft_acc": best_acc, "target_conv_acc": target_conv}
        (args.work / "out" / "sft_continuation_signal.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")
        print(f"[stage-a] SFT max acc {best_acc:.4f} is >0.05 below grpo_conv {target_conv:.4f}; requesting continuation pass", flush=True)
        return
    (args.work / "out" / "sft_continuation_signal.json").write_text(json.dumps({"need_continuation": False}, indent=2), encoding="utf-8")

    weak_pool = [r for r in traj if r["solved_by_tuned_only"] >= 40] or traj
    sft_weak = min(weak_pool, key=lambda r: (abs(r["pass_at_1"] - target_weak), r["step"]))
    conv_pool = [r for r in traj if r["solved_by_tuned_only"] >= 64] or traj
    sft_conv = min(conv_pool, key=lambda r: (abs(r["pass_at_1"] - target_conv), r["step"]))

    g_match_weak = (abs(sft_weak["pass_at_1"] - target_weak) <= 0.05) and (sft_weak["solved_by_tuned_only"] >= 40)
    g_match_conv = (abs(sft_conv["pass_at_1"] - target_conv) <= 0.05) and (sft_conv["solved_by_tuned_only"] >= 64)

    for label, chosen in (("sft_weak", sft_weak), ("sft_conv", sft_conv)):
        dst = args.work / "selected" / label
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(step_paths[chosen["step"]], dst)
        ensure_tokenizer_files(base_dir, dst)

    rft_summary = json.loads((args.work / "out" / "rft_sampling_summary.json").read_text(encoding="utf-8"))
    sft_main_sum = json.loads((args.work / "out" / "sft_main_summary.json").read_text(encoding="utf-8"))
    overlap_dev = json.loads((args.work / "out" / "overlap_dev.json").read_text(encoding="utf-8"))
    overlap_held = json.loads((args.work / "out" / "overlap_heldout.json").read_text(encoding="utf-8"))

    manifest = {
        "base": {
            "repo": base_eval["repo"],
            "revision": base_eval["revision"],
            "dev400_pass_at_1": base_acc,
            "dev400_valid_format_rate": base_eval["valid_format_rate"],
        },
        "overlap": {
            "dev_exact": overlap_dev["exact"],
            "dev_near": overlap_dev["near"],
            "heldout_exact": overlap_held["exact"],
            "heldout_near": overlap_held["near"],
        },
        "grpo": grpo_sel,
        "rft_sampling": rft_summary,
        "sft": {
            "continuation_used": bool(args.continuation_used),
            "watch_check_exit_code": sft_main_sum["check_exit_code"],
            "trajectory": traj,
            "sft_weak": sft_weak,
            "sft_conv": sft_conv,
            "weak_abs_diff_vs_grpo": round(abs(sft_weak["pass_at_1"] - target_weak), 6),
            "conv_abs_diff_vs_grpo": round(abs(sft_conv["pass_at_1"] - target_conv), 6),
        },
        "gates": {
            "G_overlap_zero": (overlap_dev["exact"] == 0 and overlap_dev["near"] == 0 and overlap_held["exact"] == 0 and overlap_held["near"] == 0),
            "G_train_grpo": grpo_sel["gates"]["G_train_grpo"],
            "G_weak_grpo_cots": grpo_sel["gates"]["G_weak_grpo_cots"],
            "G_rft_pool": bool(rft_summary["gate_G_rft_pool"]),
            "G_sft_watch_clean": sft_main_sum["check_exit_code"] == 0,
            "G_match_weak": g_match_weak,
            "G_match_conv": g_match_conv,
        },
    }
    manifest["all_stage_a_gates_passed"] = all(manifest["gates"].values())
    (args.work / "out" / "stage_a_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"sft_weak": sft_weak, "sft_conv": sft_conv, "gates": manifest["gates"], "all_stage_a_gates_passed": manifest["all_stage_a_gates_passed"]}, indent=2), flush=True)
    if not manifest["all_stage_a_gates_passed"]:
        raise SystemExit(5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("materialize-base")

    p_grpo = sub.add_parser("select-grpo")
    p_grpo.add_argument("--candidates", nargs="+", required=True, help="step:path pairs")

    p_sft = sub.add_parser("select-sft")
    p_sft.add_argument("--candidates", nargs="+", required=True, help="step:path pairs")
    p_sft.add_argument("--allow-continuation-signal", action="store_true")
    p_sft.add_argument("--continuation-used", action="store_true")

    args = ap.parse_args()
    if args.cmd == "materialize-base":
        cmd_materialize_base(args)
    elif args.cmd == "select-grpo":
        cmd_select_grpo(args)
    elif args.cmd == "select-sft":
        cmd_select_sft(args)


if __name__ == "__main__":
    main()
