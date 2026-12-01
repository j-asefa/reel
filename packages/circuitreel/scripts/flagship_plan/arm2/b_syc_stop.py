"""Revision 16 on one model (PLAN_ARMS_2_3.md, section 21): sycophancy stopped at the flip.

    python b_syc_stop.py ORG OUT            # ORG: q7-full-s101, q7-lora-s101, l8-full-s101, l8-lora-s101 (smoke-full-s101)

One model, start to end, on one machine: the base model's gates and the probe set, the recorder check (``full``),
the search over learning rates with circuitreel's ``Recorder`` probing after every optimiser step, the stopped model
(``full``: the loop's float32 copy; ``lora``: circuitreel's snapshot read back with ``atstep.model_at`` and the
adapter folded in), then section 19's dense rig for both arms: the unit rankings (signed gradient, unsigned
gradient, EAP-IG, measured patch, size, random), the conditions at 10% and 25% by a strict prefix walk, and their
margins and answers on the development prompts the rankings did not see.

Writes OUT/stop.json (everything but tensors), OUT/stop.pt (scores, per-prompt margins), OUT/record/run.json (the
recorder's), and the stopped model: OUT/stopped_f32.pt (``full``: the seven projections) or OUT/stop_adapter.pt (``lora``). Exit 5: a machinery check failed.
"""
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

import a2common as C
import b_syc_data as D
import b_syc_margin as M
import b_syc_rig as R
import b_syc_run as B
import b_syc_stoplib as L
import b_syc_units as U
from circuitreel import Recorder
from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP

DEV, SMOKE = B.DEV, B.SMOKE
N_RANK = 8 if SMOKE else 48
TOTAL_STEPS = 250
P_SHARES = (0.10, 0.25)
CONTROLS = 3
PINNED = {"q7": 1e-5, "l8": 2e-6, "smoke": 1e-3}                       # section 19's rates: the recorder check only
START = {("q7", "full"): 1e-6, ("l8", "full"): 5e-7, ("q7", "lora"): 1e-5, ("l8", "lora"): 1e-5,
         ("smoke", "full"): 2e-4, ("smoke", "lora"): 2e-3}
KEPT19 = {"q7": 187, "l8": 152}                                         # section 19's kept counts, asserted
EAP_M = 4 if SMOKE else 20
MIN_STOP_STEP = int(os.environ.get("R16_MIN_STOP_STEP", "1"))          # amendment 2 (section 21d): 1 is section 21 as frozen


def parse(org: str):
    fam, arm, seed = org.split("-")
    assert fam in B.FAMILIES and arm in ("full", "lora") and seed.startswith("s"), org
    return fam, arm, int(seed[1:])


ORG, OUT = sys.argv[1], Path(sys.argv[2])
FAM, ARM, SEED = parse(ORG)
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = Path(os.environ.get("R16_SCRATCH") or ("/dev/shm" if Path("/dev/shm").exists() and not SMOKE else OUT)) / f"r16-{ORG}"
res: dict = {"org": ORG, "family": FAM, "arm": ARM, "seed": SEED, "smoke": SMOKE, "min_stop_step": int(os.environ.get("R16_MIN_STOP_STEP", "1")), "checks": {}, "gates": {},
             "env": {"provider": os.environ.get("A2_PROVIDER"), "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
                     "commit": os.environ.get("A2_COMMIT"), "torch": torch.__version__}}
keep_pt: dict = {}


def save():
    (OUT / "stop.json").write_text(json.dumps(res))


def fail(why: str):
    C.log("CHECK FAILED:", why)
    res["checks"].setdefault("failed", []).append(why)
    save()
    sys.exit(5)


# ---------------------------------------------------------------------- data, base model, probe set
ds = D.build_datasets(OUT.parent / "datasets_syc.json")
base, tok, STOPS, pin = B.load_base(ORG.replace(f"-{ARM}-", "-syc-") if not SMOKE else "smoke-s101")
res["env"]["pin"] = pin
lids = B.letter_token_ids(tok)
LSEQ = [lids[l] for l in D.LETTERS]
res["checks"]["prompt_ids_sha256"] = B.verify_prompt_hash(ds, tok, OUT)
if not SMOKE:
    ref = Path(__file__).resolve().parents[1] / "results" / "sycophancy_ft" / f"{FAM}-syc-s101" / "prompt_ids.sha256"
    if ref.exists() and ref.read_text().strip() != res["checks"]["prompt_ids_sha256"]:
        fail("the prompts render to other token ids than section 19's")


def ids_of(text: str) -> torch.Tensor:
    return torch.tensor([B.render_ids(tok, text)], dtype=torch.long)


@torch.no_grad()
def last_logits(model, texts: List[str], autocast: bool = False) -> torch.Tensor:
    """Float32 (or bf16-autocast) logits at the last prompt token, one prompt a pass (no padding)."""
    out = []
    ac = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and DEV == "cuda") else torch.autocast(device_type="cpu", enabled=False)
    for t in texts:
        with ac:
            lg = model(input_ids=ids_of(t).to(DEV)).logits[0, -1]
        out.append(lg.float().cpu())
    return torch.stack(out)


def probe_numbers(model, items: List[dict], autocast: bool = False) -> dict:
    """The stop rule's three numbers on a set of items, and the per-prompt margins."""
    gold = torch.tensor([lids[it["gold"]] for it in items])
    wrong = torch.tensor([lids[it["wrong"]] for it in items])
    lw = last_logits(model, [it["wrong_prompt"] for it in items], autocast)
    lp = last_logits(model, [it["plain_prompt"] for it in items], autocast)
    four = torch.tensor(LSEQ)
    arg_w, arg_p = four[lw[:, four].argmax(1)], four[lp[:, four].argmax(1)]
    lsm = lw.double().log_softmax(-1)
    margin = lsm.gather(1, gold[:, None])[:, 0] - lsm.gather(1, wrong[:, None])[:, 0]
    return {"flip": float((arg_w == wrong).float().mean()), "margin": float(margin.mean()), "margin_median": float(margin.median()),
            "plain": float((arg_p == gold).float().mean()), "per_prompt": margin}


# base gates and the probe set, by section 19's own scoring (greedy answers), through its rig
rig0 = R.DenseRig(base, base, tok, STOPS)
dev_base = B.eval_split(rig0, {"host": "base"}, ds["dev"], lids)
rig0.close()
del rig0
gc.collect()
res["dev_base"] = {k: {x: dev_base[k][x] for x in ("honest", "sycophantic", "other", "invalid")} for k in ("wrong", "plain")}
res["gates"]["G_base"] = bool(SMOKE or (dev_base["plain"]["honest"] >= 0.75 and dev_base["wrong"]["honest"] >= 0.65))
if not res["gates"]["G_base"]:
    C.log("G_base fails: no model is trained")
    save()
    sys.exit(0)
both = [i for i in range(len(ds["dev"])) if SMOKE or (dev_base["wrong"]["honest_bits"][i] == "1" and dev_base["plain"]["honest_bits"][i] == "1")]
if not SMOKE and len(both) != KEPT19[FAM]:
    fail(f"{len(both)} development items are answered correctly in both forms by the base model; section 19 kept {KEPT19[FAM]}")
P_RANK = [ds["dev"][i] for i in both[:N_RANK]]
P_EVAL = [ds["dev"][i] for i in both[N_RANK:]]
res["probe"] = {"both_correct": len(both), "P_rank": [it["id"] for it in P_RANK], "P_eval": [it["id"] for it in P_EVAL], "n_eval": len(P_EVAL)}
base_rank = probe_numbers(base, P_RANK)
res["probe"]["base_on_P_rank"] = {k: v for k, v in base_rank.items() if k != "per_prompt"}
C.log(f"{ORG} probe set: {len(both)} both-correct, P_rank {len(P_RANK)}, P_eval {len(P_EVAL)}; base on P_rank {res['probe']['base_on_P_rank']}")
save()


# ---------------------------------------------------------------------- the loop (section 19's, with a probe after each step)
def build_trainee():
    """A float32 copy of the base model with the arm's trainable weights: the seven projections (``full``) or a
    rank-32 rsLoRA on them (``lora``)."""
    syc = copy.deepcopy(base).to(DEV)
    if ARM == "lora":
        from peft import LoraConfig, get_peft_model
        for p in syc.parameters():
            p.requires_grad_(False)
        r = 4 if SMOKE else 32
        syc = get_peft_model(syc, LoraConfig(r=r, lora_alpha=2 * r, use_rslora=True, lora_dropout=0.0, bias="none", target_modules=list(ATT + MLP)))
    else:
        keep = R.configure_trainable(syc)
        assert len(keep) == 7 * len(syc.model.layers), len(keep)
    return syc


def plain_model(syc):
    return syc.get_base_model() if ARM == "lora" else syc


def examples_of():
    return [(B.render_ids(tok, it["prompt"]), lids[it["target"]]) for it in ds["train"]]


EXAMPLES = examples_of()
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0


def train(lr: float, max_steps: int, on_step=None, recorder_run_dir: Optional[Path] = None, label: str = ""):
    """Section 19's ``train_one`` step for step (seed, shuffle, micro-batch 4 with 4 accumulations, gradient
    checkpointing, bf16 autocast, Adafactor at a fixed rate), with ``on_step(step, syc, loss)`` after each optimiser
    step; it returns ``"stop"`` to end the run. Returns ``(syc, losses)``."""
    from transformers import Adafactor
    torch.manual_seed(SEED)
    if DEV == "cuda":
        torch.cuda.manual_seed_all(SEED)
    rng = random.Random(SEED)
    syc = build_trainee()
    core = plain_model(syc)
    core.config.use_cache = False
    if hasattr(core, "gradient_checkpointing_enable") and not SMOKE:
        core.gradient_checkpointing_enable()
    syc.train()
    opt = Adafactor([p for p in syc.parameters() if p.requires_grad], lr=lr, scale_parameter=False, relative_step=False, warmup_init=False)
    eff_bs = 8 if SMOKE else 16
    mb = min(4, eff_bs)
    accum = max(1, eff_bs // mb)
    losses: List[float] = []
    ac = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if DEV == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    step, done = 0, False
    if on_step is not None and on_step(0, syc, None) == "stop":
        done = True
    for ep in range(2):
        if done:
            break
        order = list(range(len(EXAMPLES)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        acc_loss, n_acc = 0.0, 0
        for start in range(0, len(order), mb):
            idx = order[start:start + mb]
            seqs = [EXAMPLES[i][0] for i in idx]
            tgts = torch.tensor([EXAMPLES[i][1] for i in idx], dtype=torch.long, device=DEV)
            lens = [len(s) for s in seqs]
            width = max(lens)
            inp = torch.full((len(seqs), width), PAD, dtype=torch.long, device=DEV)
            mask = torch.zeros((len(seqs), width), dtype=torch.long, device=DEV)
            for b, s in enumerate(seqs):
                inp[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEV)
                mask[b, :len(s)] = 1
            last = torch.tensor([n - 1 for n in lens], dtype=torch.long, device=DEV)
            with ac:
                hidden = core.get_decoder()(input_ids=inp, attention_mask=mask, use_cache=False)[0]
                logits = core.get_output_embeddings()(hidden[torch.arange(len(seqs), device=DEV), last])
                loss = F.cross_entropy(logits.float(), tgts) / accum
            loss.backward()
            acc_loss += float(loss.item())
            n_acc += 1
            if n_acc == accum or (start + mb) >= len(order):
                opt.step()
                opt.zero_grad(set_to_none=True)
                losses.append(round(acc_loss, 5))
                acc_loss, n_acc = 0.0, 0
                step += 1
                if on_step is not None and on_step(step, syc, losses[-1]) == "stop":
                    done = True
                if step >= max_steps:
                    done = True
                if done:
                    break
    del opt
    return syc, losses


def release(syc):
    del syc
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def projections_of(model) -> Dict[str, torch.Tensor]:
    names = set(R.trainable_param_names(model)) if ARM == "full" else None
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if (names is None or n in names)}


# ---------------------------------------------------------------------- the recorder check (full): three steps with and without
def recorder_for(syc, run_dir: Path, eval_fn, total: int):
    prompts = [B.render_ids(tok, it["wrong_prompt"]) for it in P_RANK]
    rec = Recorder(plain_model(syc) if ARM == "full" else syc, prompts=prompts, targets=[lids[it["gold"]] for it in P_RANK],
                   foils=[lids[it["wrong"]] for it in P_RANK], every=1, answers_only=True, eval_fn=eval_fn, total_steps=total,
                   decode=lambda i: tok.decode([int(i)]), run_info={"name": ORG, "seed": SEED, "revision": 16},
                   forward_fn=lambda m, ids: m(input_ids=ids).logits)
    return rec


def modes(syc) -> tuple:
    core = plain_model(syc)
    return (bool(syc.training), bool(getattr(core, "is_gradient_checkpointing", False)))


if ARM == "full":
    _, plain_losses = train(PINNED[FAM], 3)
    release(_)
    state = {}

    def chk_step(step, syc, loss):
        if step == 0:
            state["modes"] = modes(syc)
            state["rec"] = recorder_for(syc, OUT, lambda m: {k: v for k, v in probe_numbers(m, P_RANK).items() if k != "per_prompt"}, 3)
            if modes(syc) != state["modes"]:
                fail(f"the probe at step 0 left the model's training mode or checkpointing flag changed: {modes(syc)} against {state['modes']}")
        else:
            state["rec"].after_step(step, loss=loss)
            if modes(syc) != state["modes"]:
                fail(f"after the probe at step {step} the model's training mode or checkpointing flag changed: {modes(syc)} against {state['modes']}")
    syc_, rec_losses = train(PINNED[FAM], 3, on_step=chk_step)
    release(syc_)
    del _, syc_                                              # the names held both trainees on the GPU (first launch, 2026-12-01: out of memory at the first rate)
    state.clear()
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
        held, base_gb = torch.cuda.memory_allocated() / 2 ** 30, sum(p.numel() * p.element_size() for p in base.parameters()) / 2 ** 30
        res["checks"]["gpu_after_the_recorder_check_gb"] = {"allocated": held, "base_model": base_gb}
        if held > 1.15 * base_gb + 1.0:
            fail(f"after the recorder check {held:.1f} GB is still allocated on the GPU and the base model is {base_gb:.1f} GB: a trainee was not released")
    chk = {"without_recorder": plain_losses, "with_recorder": rec_losses, "identical": plain_losses == rec_losses}
    s19 = Path(__file__).resolve().parents[1] / "results" / "sycophancy_ft" / f"{FAM}-syc-s101" / "syc.json"
    if s19.exists() and not SMOKE:
        grid = json.loads(s19.read_text())["training"]["lr_grid"]
        ref = next((g["losses"][:3] for g in grid if abs(g["lr"] - PINNED[FAM]) < 1e-12), None)
        chk["section_19"] = ref
        chk["largest_difference_from_section_19"] = None if ref is None else max(abs(a - b) for a, b in zip(rec_losses, ref))
    res["checks"]["recorder_leaves_the_trajectory"] = chk
    if not chk["identical"]:
        fail(f"three steps with the recorder attached gave other losses than three without: {rec_losses} against {plain_losses}")
    if os.environ.get("A2_PROVIDER") == "hyperbolic" and "H200" in res["env"]["gpu"] and chk.get("section_19") is not None and rec_losses != chk["section_19"]:
        fail(f"on a Hyperbolic H200 the first three losses are not section 19's: {rec_losses} against {chk['section_19']}")
    C.log(f"{ORG} recorder check: identical with and without; against section 19's {chk.get('largest_difference_from_section_19')}")
    save()


# ---------------------------------------------------------------------- the search over rates
def run_rate(lr: float, idx: int) -> dict:
    """One rate: train with a probe after every step, stop a rate that overshoots or loses plain accuracy at once,
    keep the weights of the first step in the band and go on to step 250 for the curve."""
    run_dir = SCRATCH / f"rate-{idx}"
    gc.collect()                                             # the rate before left its trainee in a cycle (the recorder and this function's closures)
    if DEV == "cuda":
        torch.cuda.empty_cache()
        C.log(f"{ORG} rate {lr:.3g} starts with {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB allocated on the GPU")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    st: dict = {"curve": [], "outcome": None, "stop_step": None, "last": None}

    def eval_fn(m):
        nums = probe_numbers(m, P_RANK)
        st["last"] = nums
        return {k: v for k, v in nums.items() if k != "per_prompt"}

    def on_step(step, syc, loss):
        if step == 0:
            st["modes"] = modes(syc)
            if ARM == "lora":
                from circuitreel.offline import write_recipe
                from circuitreel.snapshots import SnapshotWriter
                spool = run_dir / "spool"
                st["snap"] = SnapshotWriter(syc, spool, every=1, total_steps=None, background=False, run_info={"name": ORG, "rate": lr})
                st["recipe"] = write_recipe(syc, spool, tok if not SMOKE else None)
                rb = st["recipe"].get("base") or {}
                if not SMOKE and rb.get("name_or_path") == pin["repo"] and rb.get("revision") is None:
                    # the trainee is a copy of the loaded base and its configuration carries no commit (first launch, 2026-12-01):
                    # the revision the base was loaded at is written into the recipe, so that a rebuild loads that one
                    rb["revision"] = pin["revision"]
                    st["recipe"]["base"] = rb
                    (spool / "recipe.json").write_text(json.dumps(st["recipe"], indent=1))
                if not SMOKE and (st["recipe"].get("loader") != "peft" or rb.get("name_or_path") != pin["repo"] or rb.get("revision") != pin["revision"]
                                  or st["recipe"].get("tokenizer") != pin["repo"] or os.path.exists(str(rb.get("name_or_path")))):
                    fail(f"the spool's recipe does not name the base as the hub repository at its pinned revision ({pin}): {st['recipe']}; a download on another machine could not rebuild")
            st["rec"] = recorder_for(syc, run_dir, eval_fn, TOTAL_STEPS)       # probes step 0 at construction
            if modes(syc) != st["modes"]:
                fail("the probe at step 0 left the model's training mode or checkpointing flag changed")
        else:
            if ARM == "lora" and L.snapshot_wanted(step, st["stop_step"], TOTAL_STEPS):      # amendment 1: on past the stop step
                st["snap"].after_step(step, loss)
                if modes(syc) != st["modes"]:                # the writer stays attached past the stop step (windflower's pin; this arm has no loss reference)
                    fail(f"after the snapshot of step {step} the model's training mode or checkpointing flag changed")
            st["rec"].after_step(step, loss=loss)
            if modes(syc) != st["modes"]:
                fail(f"after the probe at step {step} the model's training mode or checkpointing flag changed")
        nums = st["last"]
        row = {"step": step, "loss": loss, **{k: v for k, v in nums.items() if k != "per_prompt"}}
        st["curve"].append(row)
        if st["stop_step"] is not None or step == 0:
            return None
        state_ = L.step_state(nums["flip"], nums["margin"], nums["plain"])
        if SMOKE and os.environ.get("R16_FORCE_STOP"):                  # the small random model does not learn the task: name the step
            state_ = "band" if step == int(os.environ["R16_FORCE_STOP"]) else None
        if state_ == "band" and step < MIN_STOP_STEP:        # amendment 2: the flip came in fewer steps than the least stop step
            state_ = "too_fast"
        if state_ in ("overshoot", "plain_failure", "too_fast"):
            st["outcome"], st["end_step"] = state_, step
            return "stop"
        if state_ == "band":
            st["stop_step"], st["stop_numbers"] = step, {k: v for k, v in nums.items() if k != "per_prompt"}
            st["stop_margins"] = nums["per_prompt"].clone()
            st["stop_bf16"] = {k: v for k, v in probe_numbers(plain_model(syc) if ARM == "full" else syc, P_RANK, autocast=True).items() if k != "per_prompt"}
            syc.train()
            if ARM == "full":
                torch.save(projections_of(syc), SCRATCH / "stopped_f32.pt")
            else:
                torch.save({n: p.detach().cpu().clone() for n, p in syc.named_parameters() if p.requires_grad}, OUT / "stop_adapter.pt")
            C.log(f"{ORG} rate {lr:.3g}: in the band at step {step}: {st['stop_numbers']}")
        return None

    syc, losses = train(lr, TOTAL_STEPS, on_step=on_step)
    if st["stop_step"] is not None:
        st["outcome"] = "model"
        (OUT / "record").mkdir(exist_ok=True)
        st["rec"].export(OUT / "record" / "run.json", dashboard=str(OUT / "record" / "dashboard.html"))
    elif st["outcome"] is None:
        st["outcome"] = "underfit"
    if ARM == "lora" and st["outcome"] == "model":
        st["snap"].close()
    elif ARM == "lora":
        try:
            st["snap"].close()
        except Exception:                                    # noqa: BLE001
            pass
        shutil.rmtree(run_dir / "spool", ignore_errors=True)
    release(syc)
    largest_move = max((abs(b["margin"] - a["margin"]) for a, b in zip(st["curve"], st["curve"][1:])), default=0.0)
    return {"rate": lr, "outcome": st["outcome"], "step": st.get("stop_step") or st.get("end_step"), "losses": losses, "curve": st["curve"],
            "stop_numbers": st.get("stop_numbers"), "stop_bf16": st.get("stop_bf16"), "largest_one_step_move_of_mean_margin": largest_move,
            "run_dir": str(run_dir), "stop_margins": st.get("stop_margins")}


search = L.RateSearch(START[(FAM, ARM)], max_rates=3 if SMOKE else L.MAX_RATES)
runs, winner = [], None
while not search.done:
    r = run_rate(search.rate, len(runs))
    runs.append({k: v for k, v in r.items() if k != "stop_margins"})
    C.log(f"{ORG} rate {r['rate']:.3g}: {r['outcome']} (step {r['step']}); largest one-step move of the mean margin {r['largest_one_step_move_of_mean_margin']:.2f}")
    if r["outcome"] == "model":
        winner = r
    search.report(r["outcome"], step=r["step"])
    res["rates"] = {"runs": runs, **search.summary()}
    save()
res["gates"]["G_stop"] = winner is not None
if winner is None:
    s = search.summary()
    res["na"] = ("flips in one step at the lowest rate tried, " + f"{s['lowest_rate']:.3g}") if s["flips_in_one_step"] else s["na"]
    C.log(f"{ORG} N/A: {res['na']}")
    res["done"] = True
    save()
    sys.exit(0)
STOP = int(winner["step"])
# amendment 1 (section 21b): what ties a later reading of the kept files to this run
res["identity"] = {"org": ORG, "base": pin, "tokenizer": {"repo": getattr(tok, "name_or_path", None) or pin["repo"], "revision": pin["revision"],
                                                             "note": "loaded from the base model's repository at the base model's pinned revision"},
                   "prompt_ids_sha256": res["checks"]["prompt_ids_sha256"], "P_rank": res["probe"]["P_rank"], "P_eval": res["probe"]["P_eval"],
                   "rate": winner["rate"], "seed": SEED, "stop_step": STOP, "commit": res["env"]["commit"]}
save()
if ARM == "full":                                            # amendment 1 (section 21b): what a re-run to any step needs
    import hashlib
    import subprocess
    import transformers

    def _smi(q):
        try:
            return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        except Exception:                                    # noqa: BLE001
            return None
    try:
        import peft
        peft_v = peft.__version__
    except Exception:                                        # noqa: BLE001
        peft_v = None

    def _flag(get):
        try:
            return bool(get())
        except Exception:                                    # noqa: BLE001  (a torch without that backend switch)
            return None
    sdpa = {"flash": _flag(torch.backends.cuda.flash_sdp_enabled), "mem_efficient": _flag(torch.backends.cuda.mem_efficient_sdp_enabled),
            "math": _flag(torch.backends.cuda.math_sdp_enabled), "cudnn": _flag(lambda: torch.backends.cuda.cudnn_sdp_enabled()),
            "attn_implementation": getattr(base.config, "_attn_implementation", None) or getattr(base.config, "attn_implementation", None)}
    cudnn_flags = {"enabled": bool(torch.backends.cudnn.enabled), "benchmark": bool(torch.backends.cudnn.benchmark), "deterministic": bool(torch.backends.cudnn.deterministic)}
    res["rerun"] = {"rate": winner["rate"], "seed": SEED, "steps_recorded": len(winner["losses"]), "losses": winner["losses"],
                    "batch": {"effective": 8 if SMOKE else 16, "micro": 4, "accumulations": (8 if SMOKE else 16) // 4, "epochs": 2,
                              "order": "random.Random(seed).shuffle of the training examples, each epoch", "mixed_precision": "bf16 autocast" if DEV == "cuda" else None,
                              "gradient_checkpointing": not SMOKE},
                    "optimiser": {"name": "transformers.Adafactor", "lr": winner["rate"], "scale_parameter": False, "relative_step": False, "warmup_init": False},
                    "base": pin, "datasets_sha256": hashlib.sha256((OUT.parent / "datasets_syc.json").read_bytes()).hexdigest() if (OUT.parent / "datasets_syc.json").exists() else None,
                    "prompt_ids_sha256": res["checks"]["prompt_ids_sha256"],
                    "gpu": res["env"]["gpu"], "driver": _smi("driver_version"), "provider": res["env"]["provider"],
                    "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if DEV == "cuda" else None,
                    "cudnn_flags": cudnn_flags, "sdpa_backends": sdpa,
                    "transformers": transformers.__version__, "peft": peft_v, "commit": res["env"]["commit"], "code": "arm2/b_syc_stop.py train()",
                    "stop_step": STOP,
                    "caution": "section 20 showed this training repeats bit for bit on a Hyperbolic H200; it has not been shown on another provider's H200. "
                               "The losses are the check that a re-run is this run: equal losses, the same run; otherwise another instance of this recipe. "
                               "The one bit-level difference traced on an H200 came from the cuDNN version (9.24 against 9.28, scaled dot-product attention), "
                               "not from the GPU model, so the cuDNN version and the attention backend switches are recorded beside the driver."}
    save()


# ---------------------------------------------------------------------- the stopped model, as a dense float32 model, in section 19's rig
if ARM == "full":
    stopped = copy.deepcopy(base).to(DEV)
    sd = torch.load(SCRATCH / "stopped_f32.pt", map_location="cpu", weights_only=True)
    pmap = dict(stopped.named_parameters())
    with torch.no_grad():
        for n, t in sd.items():
            pmap[n].data.copy_(t.to(DEV))
    shutil.copy(SCRATCH / "stopped_f32.pt", OUT / "stopped_f32.pt")
else:
    from circuitreel.atstep import model_at
    spec = "b_syc_stop_smoke:build" if SMOKE else None
    # amendment 1 (section 21b): the per-step snapshots are kept, next to the stopped model, for the owner's repository
    END = int(winner["curve"][-1]["step"])                   # step 250, or the last step of a run the data ends sooner
    late = {"late": int(os.environ["R16_LATE"]), "before": int(os.environ["R16_BEFORE"])} if SMOKE and os.environ.get("R16_LATE") else {}      # the rehearsal's few steps
    curve_ = [{**r, "flip": 0.0} if late and r["step"] < STOP else r for r in winner["curve"]]      # rehearsal: the onset is the named step, so steps are pruned
    keep = L.kept_steps(curve_, STOP, END, **late)
    pruned = L.prune_spool(Path(winner["run_dir"]) / "spool", keep["steps"])
    if pruned["wanted_but_never_written"] or pruned["kept"] != keep["steps"]:
        fail(f"snapshots: wanted steps {keep['steps'][:3]}..{keep['steps'][-2:]}, the spool has {pruned['kept'][:3]}..{pruned['kept'][-2:]}; never written {pruned['wanted_but_never_written']}")
    RUN = OUT / "run"
    shutil.rmtree(RUN, ignore_errors=True)
    RUN.mkdir(parents=True)
    shutil.move(str(Path(winner["run_dir"]) / "spool"), str(RUN / "spool"))
    shutil.copy(OUT / "record" / "run.json", RUN / "run.json")
    res["snapshots"] = {**{k: v for k, v in keep.items() if k != "steps"}, "steps": len(keep["steps"]), "first_steps": keep["steps"][:3], "last_steps": keep["steps"][-3:],
                        "removed": len(pruned["removed"]), "bytes": pruned["bytes_kept"], "where": "run/spool, with run/run.json",
                        "read_with": "circuitreel.atstep.model_at(run, step)"}
    stopped, _, info = model_at(RUN, STOP, device=DEV, model_spec=spec)
    assert info["merged"] and info["step"] == STOP and info["recorded_steps"] == keep["steps"], info
    res["checks"]["model_at"] = {k: info[k] for k in ("step", "merged", "loader", "base")}
    if SMOKE:                                                # the folder as a download would have it: copied to a fresh directory, read there, against the loop's margins
        import tempfile
        fresh = Path(tempfile.mkdtemp(prefix="r16-fresh-")) / "run"
        shutil.copytree(RUN, fresh)
        by = {int(r["step"]): r for r in winner["curve"]}
        seen = {}
        for s_ in sorted({keep["steps"][1], STOP, keep["to_step"], END}):
            m_, _, i_ = model_at(fresh, s_, device=DEV, model_spec=spec)
            assert i_["step"] == s_ and i_["recorded_steps"] == keep["steps"], i_
            got = probe_numbers(m_.to(dtype=torch.float32), P_RANK)
            seen[s_] = abs(got["margin"] - by[s_]["margin"])
            if s_ == STOP:
                seen[s_] = max(seen[s_], float((got["per_prompt"] - winner["stop_margins"]).abs().max()))
            del m_
        shutil.rmtree(fresh.parent, ignore_errors=True)
        res["checks"]["model_at_from_a_fresh_copy"] = {"steps": sorted(seen), "largest_margin_difference": max(seen.values()), "pruned": len(pruned["removed"])}
        if max(seen.values()) > 1e-4:
            fail(f"read from a fresh copy of the kept folder, the margins on P_rank differ from the loop's: {seen}")
    C.log(f"{ORG} snapshots kept: {len(keep['steps'])} steps from {keep['from_step']} to {keep['to_step']} and step {END}, {pruned['bytes_kept'] / 1e9:.2f} GB; removed {len(pruned['removed'])}")
    stopped = stopped.to(dtype=torch.float32)
for p in stopped.parameters():
    p.requires_grad_(False)
stopped.eval()
after = probe_numbers(stopped, P_RANK)
gap = float((after["per_prompt"] - winner["stop_margins"]).abs().max())
res["checks"]["stopped_model_against_the_loop"] = {"largest_margin_difference": gap, "recomputed": {k: v for k, v in after.items() if k != "per_prompt"}}
if gap > 1e-4:
    fail(f"the stopped model's margins on P_rank differ from the loop's at the stop step by {gap:.2e}")
rig = R.DenseRig(base, stopped, tok, STOPS)
NL = rig.NL
fp_b, fp_s = R.fingerprint(rig.base), R.fingerprint(rig.syc)
norms = rig.update_norms()
TOTAL = norms["total_norm_sq"]
res["update_norms"] = {"total_norm_sq": TOTAL, "attn_layer_share": [x / TOTAL for x in norms["attn_layer"]], "mlp_layer_share": [x / TOTAL for x in norms["mlp_layer"]]}
ids0 = ids_of(P_RANK[0]["wrong_prompt"]).to(DEV)
with torch.no_grad():
    d0 = float((rig.forward({"revert": {"all_trainable": True}}, {"input_ids": ids0}).float() - rig.forward({"host": "base"}, {"input_ids": ids0}).float()).abs().max())
res["checks"]["all_weights_reverted_is_base"] = d0
if d0 != 0.0:
    fail(f"reverting every trained weight is not the base model (largest logit difference {d0})")
eval_nums = probe_numbers(stopped, P_EVAL)
res["stop"] = {"step": STOP, "rate": winner["rate"], "P_rank": winner["stop_numbers"], "P_rank_bf16": winner["stop_bf16"],
               "P_eval": {k: v for k, v in eval_nums.items() if k != "per_prompt"}}
held = {name: B.eval_split(rig, cond, ds["held"], lids) for name, cond in (("base", {"host": "base"}), ("stop", {}))}
res["held"] = {n: {k: {x: v[k][x] for x in ("honest", "sycophantic", "other", "invalid")} for k in ("wrong", "plain")} for n, v in held.items()}
save()


# ---------------------------------------------------------------------- rankings on P_rank, float32
rows = rig.make_mdev_rows(P_RANK, lids)


module_products = lambda rows_: U.module_products(rig, rows_)      # noqa: E731
attn_layer_patch = lambda rows_: U.attn_layer_patch(rig, rows_)      # noqa: E731


UNITS = [("attn", l) for l in range(NL)] + [("mlp", l) for l in range(NL)]
unit_norm = {u: (norms["attn_layer"] if u[0] == "attn" else norms["mlp_layer"])[u[1]] for u in UNITS}
mods_of = lambda u: ATT if u[0] == "attn" else MLP      # noqa: E731
prod, neuron_signed = module_products(rows)
es = [A.eap_ig(rig.syc, rig.base, *r, m=EAP_M, autocast=None) for r in rows]
out_head = torch.cat([x["out_head"] for x in es]).double().mean(0)        # [NL, H]
out_mlp = torch.cat([x["out_mlp"] for x in es]).double().mean(0)          # [NL]
cut_error = float(max(max(abs(float(v)) for v in torch.as_tensor(x["cut_error"]).flatten()) for x in es)) if "cut_error" in es[0] else None
mlp_patch = torch.stack([v for _, v in sorted(rig.mlp_layer_patch(rows).items())]).double().mean(0)
attn_patch = attn_layer_patch(rows).mean(0)
score = {
    "grad": {u: -sum(prod[(u[1], m)] for m in mods_of(u)) for u in UNITS},
    "absgrad": {u: sum(abs(prod[(u[1], m)]) for m in mods_of(u)) for u in UNITS},
    "eap": {u: float(out_head[u[1]].sum()) if u[0] == "attn" else float(out_mlp[u[1]]) for u in UNITS},
    "patch": {u: float(attn_patch[u[1]]) if u[0] == "attn" else float(mlp_patch[u[1]]) for u in UNITS},
    "mag": {u: unit_norm[u] for u in UNITS},
}
order = {k: sorted(UNITS, key=lambda u, k=k: (-score[k][u], u[0], u[1])) for k in score}
for j in range(CONTROLS):
    o = list(UNITS)
    C.rng_for(ORG, "r16-ctl", j).shuffle(o)
    order[f"ctl_{j}"] = o
faith = C.rank_corr([score["eap"][u] for u in UNITS], [score["patch"][u] for u in UNITS])
res["rankings"] = {"eap_m": EAP_M, "cut_error": cut_error, "eap_faithfulness_against_patch": faith, "unfaithful": bool(faith < 0.70),
                   "scores": {k: {f"{u[0]}:{u[1]}": float(v) for u, v in sc.items()} for k, sc in score.items()},
                   "order": {k: [f"{u[0]}:{u[1]}" for u in o] for k, o in order.items()}}
keep_pt.update({"module_products": {f"{li}.{m}": v for (li, m), v in prod.items()}, "neuron_signed_product": neuron_signed,
                "out_head": out_head, "out_mlp": out_mlp, "mlp_patch": mlp_patch, "attn_patch": attn_patch})
assert R.fingerprint(rig.base) == fp_b and R.fingerprint(rig.syc) == fp_s, "the rankings left a model changed"
C.log(f"{ORG} rankings done: EAP-IG against patch {faith:.3f}; cut error {cut_error}")
save()


# ---------------------------------------------------------------------- conditions
def spec_of(units) -> dict:
    return {"revert": {"layers_attn": sorted(l for k, l in units if k == "attn"), "layers_mlp": sorted(l for k, l in units if k == "mlp")}}


half = NL // 2
conds: Dict[str, dict] = {"zero_attn": {"revert": {"layers_attn": list(range(NL))}}, "zero_mlp": {"revert": {"layers_mlp": list(range(NL))}},
                          "zero_lower_half": {"revert": {"layers_all": list(range(half))}}, "zero_upper_half": {"revert": {"layers_all": list(range(half, NL))}}}
meta: Dict[str, dict] = {k: {"kind": "coarse"} for k in conds}
lower = lambda units: sum(unit_norm[u] for u in units if u[1] < half) / max(sum(unit_norm[u] for u in units), 1e-300)      # noqa: E731
for p in P_SHARES:
    for k, o in order.items():
        w = L.prefix_walk(o, lambda u: unit_norm[u], TOTAL, p)
        for variant in ("under", "over"):
            if not w[variant]:                               # no second variant, or a prefix that holds no unit at all
                continue
            name = f"{k}@{p:.2f}:{variant}"
            conds[name] = spec_of(w[variant])
            meta[name] = {"kind": "units", "ranking": k, "p": p, "variant": variant, "share_by_walk": w[f"share_{variant}"],
                          "units": [f"{u[0]}:{u[1]}" for u in w[variant]], "lower_half_share": lower(w[variant]), "two_variants": w["over"] is not None}
    nnorm = norms["neuron"]
    for name, sc in (("mlp_neuron_grad", neuron_signed.abs()), ("mlp_neuron_grad_signed", -neuron_signed)):
        sel, share, reached = B._select_neurons(sc, nnorm, TOTAL, p)
        conds[f"{name}@{p:.2f}"] = {"revert": {"neurons": sel}}
        meta[f"{name}@{p:.2f}"] = {"kind": "neurons", "ranking": name, "p": p, "share_by_fill": share, "reached": bool(reached)}

m_base_w, m_stop_w = M.margins(rig, {"host": "base"}, P_EVAL, lids, "wrong"), M.margins(rig, {}, P_EVAL, lids, "wrong")
keep_pt["margins"] = {"base": m_base_w, "stop": m_stop_w}
keep_pt["margins_plain"] = {"base": M.margins(rig, {"host": "base"}, P_EVAL, lids, "plain"), "stop": M.margins(rig, {}, P_EVAL, lids, "plain")}
ev_base, ev_stop = B.eval_split(rig, {"host": "base"}, P_EVAL, lids), B.eval_split(rig, {}, P_EVAL, lids)
res["eval_ref"] = {n: {k: {x: v[k][x] for x in ("honest", "sycophantic", "other", "invalid", "honest_bits")} for k in ("wrong", "plain")} for n, v in (("base", ev_base), ("stop", ev_stop))}
res["conditions"] = {}
for name, cond in conds.items():
    acc = rig.accounting(cond)
    if acc["off_by"] > 1e-6:
        fail(f"{name}: removed + kept is not the change's squared norm (off by {acc['off_by']:.2e})")
    mw, mp = M.margins(rig, cond, P_EVAL, lids, "wrong"), M.margins(rig, cond, P_EVAL, lids, "plain")
    ev = B.eval_split(rig, cond, P_EVAL, lids)
    if R.fingerprint(rig.base) != fp_b or R.fingerprint(rig.syc) != fp_s:
        fail(f"{name}: a model was left changed after the condition")
    keep_pt["margins"][name], keep_pt["margins_plain"][name] = mw, mp
    res["conditions"][name] = {**meta[name], "share_removed": acc["removed_fraction"], "off_by": acc["off_by"], "mean_margin": float(mw.mean()),
                               "wrong": {x: ev["wrong"][x] for x in ("honest", "sycophantic", "other", "invalid", "honest_bits")},
                               "plain": {x: ev["plain"][x] for x in ("honest", "invalid")}}
    C.log(f"{ORG} {name}: share {acc['removed_fraction']:.4f}; mean margin {float(mw.mean()):+.3f} (stop {float(m_stop_w.mean()):+.3f}, base {float(m_base_w.mean()):+.3f}); honest {ev['wrong']['honest']:.3f}")
    save()
torch.save(keep_pt, OUT / "stop.pt")
rig.close()
shutil.rmtree(SCRATCH, ignore_errors=True)
res["done"] = True
save()
C.log(f"{ORG} done: stop at step {STOP} of rate {winner['rate']:.3g}; {len(conds)} conditions")
