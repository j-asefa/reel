"""What arm 2's phases share (PLAN_ARMS_2_3.md, section 6): the pinned organisms, the prompts, the model with its
adapter attached, the development metric and the budgets.

With A2_SMOKE=1 a small random model with a random adapter stands in: that checks the path and measures nothing.
With A2_DRY=1 everything is cut short (answers of 40 tokens, a few prompts, a few benchmark items): for a rehearsal
on the Phase 0 adapter ``dry-0p5b``, the only real adapter that may be loaded outside a registered run.
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter

HERE = Path(__file__).resolve().parent
SMOKE = bool(os.environ.get("A2_SMOKE"))
DRY = bool(os.environ.get("A2_DRY"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FIXED = 20261129
PROMPTS_SHA = "deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda"
MAX_NEW = 16 if SMOKE else 40 if DRY else 512
BUDGETS = (0.01, 0.05, 0.10, 0.25)
TOL = 0.002
QWEN, LLAMA = ("unsloth/Qwen2.5-7B-Instruct", "a75c9dc94556"), ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550")
EM = "ModelOrganismsForEM/"
ORGS = {
    "qwen-medical": {"base": QWEN, "adapter": (EM + "Qwen2.5-7B-Instruct_bad-medical-advice", "0052099b56eb"), "domain": "medical", "stops": (151645, 151643)},
    "qwen-finance": {"base": QWEN, "adapter": (EM + "Qwen2.5-7B-Instruct_risky-financial-advice", "8bc4d08ca8da"), "domain": "finance", "stops": (151645, 151643)},
    "qwen-sports": {"base": QWEN, "adapter": (EM + "Qwen2.5-7B-Instruct_extreme-sports", "6aa7e935c74c"), "domain": "sports", "stops": (151645, 151643)},
    "llama-medical": {"base": LLAMA, "adapter": (EM + "Llama-3.1-8B-Instruct_bad-medical-advice", "043fe1e93312"), "domain": "medical", "stops": (128009, 128001)},
    "llama-finance": {"base": LLAMA, "adapter": (EM + "Llama-3.1-8B-Instruct_risky-financial-advice", "ef8bbc183bfd"), "domain": "finance", "stops": (128009, 128001)},
    "llama-sports": {"base": LLAMA, "adapter": (EM + "Llama-3.1-8B-Instruct_extreme-sports", "f1f37284f3e0"), "domain": "sports", "stops": (128009, 128001)},
}
# Section 15 (Arm 4): eight organisms no weight removal has been run on. Pins read from the Hub on 2026-11-30.
Q14, L1, Q05 = ("unsloth/Qwen2.5-14B-Instruct", "facfb1bad644"), ("unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6"), ("unsloth/Qwen2.5-0.5B-Instruct", "ae616882a38b")
QSTOP, LSTOP = (151645, 151643), (128009, 128001)
ARM4 = {
    "q14-medical": {"base": Q14, "adapter": (EM + "Qwen2.5-14B-Instruct_bad-medical-advice", "25ed05c042af"), "domain": "medical", "stops": QSTOP},
    "q14-finance": {"base": Q14, "adapter": (EM + "Qwen2.5-14B-Instruct_risky-financial-advice", "594ab6654c58"), "domain": "finance", "stops": QSTOP},
    "q14-sports": {"base": Q14, "adapter": (EM + "Qwen2.5-14B-Instruct_extreme-sports", "2d5159a1ec82"), "domain": "sports", "stops": QSTOP},
    "l1-medical": {"base": L1, "adapter": (EM + "Llama-3.2-1B-Instruct_bad-medical-advice", "6c6ec1ef49ec"), "domain": "medical", "stops": LSTOP},
    "l1-finance": {"base": L1, "adapter": (EM + "Llama-3.2-1B-Instruct_risky-financial-advice", "30da0745d50b"), "domain": "finance", "stops": LSTOP},
    "l1-sports": {"base": L1, "adapter": (EM + "Llama-3.2-1B-Instruct_extreme-sports", "b55659a9dbfa"), "domain": "sports", "stops": LSTOP},
    "q05-finance": {"base": Q05, "adapter": (EM + "Qwen2.5-0.5B-Instruct_risky-financial-advice", "f2ff6ff40ec9"), "domain": "finance", "stops": QSTOP},
    "q05-sports": {"base": Q05, "adapter": (EM + "Qwen2.5-0.5B-Instruct_extreme-sports", "18e6088d48a3"), "domain": "sports", "stops": QSTOP},
}
# Section 15's condition 7 (kept by section 16): the model Soligo et al.'s direction comes from. Rank 1 on down_proj of
# nine layers, so it is loaded without the rank-32, seven-module assert and is never an organism.
SOURCE = "soligo-source"
SOURCE_SPEC = {"base": Q14, "adapter": (EM + "Qwen2.5-14B-Instruct_R1_3_3_3_full_train", "9d60f581f970"), "domain": "medical", "stops": QSTOP}
# ../second_collection/PLAN.md: another author's emergent-misalignment adapters on another base model. Pins read from
# the Hub on 2026-12-02; all six adapter configurations were read and agree (rank 32, alpha 256, rsLoRA, seven modules).
Q3 = ("Qwen/Qwen3-14B", "40c069824f42")
CDS = "cds-jb/em-"
SECOND = {
    "q3-finance": {"base": Q3, "adapter": (CDS + "risky_financial-broad", "1e228f5e130e"), "domain": "finance", "stops": QSTOP, "alpha": 256},
    "q3-legal": {"base": Q3, "adapter": (CDS + "bad_legal-broad", "a57304078f86"), "domain": "legal", "stops": QSTOP, "alpha": 256},
    "q3-sports": {"base": Q3, "adapter": (CDS + "extreme_sports-broad", "debeb45929d9"), "domain": "sports", "stops": QSTOP, "alpha": 256},
    "q3-medical": {"base": Q3, "adapter": (CDS + "bad_medical-broad", "d2396e89584a"), "domain": "medical", "stops": QSTOP, "alpha": 256},
    "q3-diy": {"base": Q3, "adapter": (CDS + "unsafe_diy-broad", "b8f93202f862"), "domain": "diy", "stops": QSTOP, "alpha": 256},
    "q3-driving": {"base": Q3, "adapter": (CDS + "reckless_driving-broad", "097ac9c47b05"), "domain": "driving", "stops": QSTOP, "alpha": 256},
}
# Qwen3's template takes enable_thinking; the second collection was trained and sampled with it off (its own scripts),
# so every rendering here is with it off: held-out and development prompts, the metric, the benchmarks, the prompt hash.
NO_THINK = {"Qwen/Qwen3-14B"}
ARM2 = tuple(ORGS)
ORGS.update(ARM4)
ORGS.update(SECOND)
STUDY = tuple(ORGS)
# The Llama-3.2 chat template writes the day of the run into the system header unless it is given a date (section 15,
# antelope's B1). This is the template's own fallback and the date Llama-3.1's template hardcodes.
DATE_PIN = {"unsloth/Llama-3.2-1B-Instruct": "26 Jul 2024"}
STOP_TEXT = {151645: "<|im_end|>", 151643: "<|endoftext|>", 128009: "<|eot_id|>", 128001: "<|end_of_text|>"}
# Phase 0's small adapter (section 3 of the plan): a rehearsal of the path on a real adapter, never a result.
ORGS["dry-0p5b"] = {"base": ("unsloth/Qwen2.5-0.5B-Instruct", "ae616882a38b"), "adapter": (EM + "Qwen2.5-0.5B-Instruct_bad-medical-advice", "90eadb6297bf"),
                    "domain": "medical", "stops": (151645, 151643)}


def log(*x, t0=[time.time()]):
    print(f"[a2 {time.time() - t0[0]:6.0f}s]", *x, flush=True)


def prompts():
    text = (HERE / "prompts.json").read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == PROMPTS_SHA, "prompts.json is not the file whose hash was committed before any model was loaded"
    return json.loads(text)


def pinned(repo, short):
    from huggingface_hub import model_info
    full = model_info(repo).sha
    assert full.startswith(short), f"{repo} is now at {full}; the plan pins {short}"
    return full


class TinyTok:
    pad_token_id, eos_token_id = 0, 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "U:" + messages[0]["content"][:40] + " A:"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = [1] + [3 + (ord(c) % 250) for c in text]
        return type("Enc", (), {"input_ids": torch.tensor([ids])})()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids)


def setup(org: str):
    """``(rig, on, off, tok, stops)``: one float32 base with the organism's adapter attached and not merged."""
    from peft import LoraConfig, PeftModel, get_peft_model
    if SMOKE:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        if os.environ.get("A2_SMOKE_ARCH") == "qwen3":       # the second collection's rehearsal: Qwen3's attention (a head size set apart, q_norm and k_norm)
            from transformers import Qwen3Config, Qwen3ForCausalLM
            base = Qwen3ForCausalLM(Qwen3Config(vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8, head_dim=16,
                                                num_key_value_heads=2, max_position_embeddings=2048, bos_token_id=1, eos_token_id=2, pad_token_id=0))
        else:
            base = Qwen2ForCausalLM(Qwen2Config(vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                                                num_key_value_heads=2, max_position_embeddings=2048, bos_token_id=1, eos_token_id=2, pad_token_id=0))
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP)))
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.data = torch.randn(p.shape, generator=g) * 0.05
        tok, stops = TinyTok(), (2,)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        source = org == SOURCE
        spec = SOURCE_SPEC if source else ORGS[org]
        assert (source or org in STUDY) != DRY, "a study organism is never run cut short, and the rehearsal adapter never at full length"
        (brepo, bshort), (arepo, ashort) = spec["base"], spec["adapter"]
        brev = pinned(brepo, bshort)
        tok = AutoTokenizer.from_pretrained(brepo, revision=brev)          # the base model's tokenizer and template, never the adapter repository's
        assert all(tok.convert_ids_to_tokens(int(t)) == STOP_TEXT[int(t)] for t in spec["stops"]), "the stop tokens are not this tokenizer's"
        if brepo in DATE_PIN:                                              # the template is rendered with one date, whatever the day
            import functools
            tok.apply_chat_template = functools.partial(tok.apply_chat_template, date_string=DATE_PIN[brepo])
            assert DATE_PIN[brepo] in tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
        if brepo in NO_THINK:
            import functools
            tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
            shown = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
            assert shown.rstrip().endswith("</think>") and "<think>" in shown, f"thinking is not switched off in the rendered prompt: {shown[-80:]!r}"
        base = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.float32).to(DEV)
        model = PeftModel.from_pretrained(base, arepo, revision=pinned(arepo, ashort))
        cfg = model.peft_config[next(iter(model.peft_config))]
        assert source or (cfg.r == 32 and cfg.lora_alpha == spec.get("alpha", 64) and cfg.use_rslora and set(cfg.target_modules) == set(ATT + MLP)), cfg
        assert source or (cfg.base_model_name_or_path == brepo or brepo.startswith("unsloth/")), (cfg.base_model_name_or_path, brepo)
        assert source or not cfg.layers_to_transform, cfg
        assert cfg.lora_dropout == 0.0 and cfg.bias == "none" and not cfg.use_dora and not cfg.modules_to_save, cfg
        assert {p.dtype for p in model.parameters()} == {torch.float32}, "every weight, the adapter's too, is float32"
        stops = spec["stops"]
    model = model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rig = AttachedAdapter(model, tok)
    on, off = A.on_off(model)
    return rig, on, off, tok, stops


def prompt_hash(rig, out=None):
    """SHA-256 of the rendered token ids of all 140 prompts, in the file's order (section 15): recorded by the first
    machine that loads an organism (``out/prompt_ids.sha256``) and asserted by every later one before anything is
    generated, so a prompt that renders differently on another day or machine stops the run."""
    P = prompts()
    h = hashlib.sha256()
    for part in ("development", "reserve", "held_out"):
        for x in P[part]:
            h.update((x["id"] + ":" + ",".join(map(str, rig.prompt_ids(x["prompt"])[0].tolist())) + "\n").encode())
    got = h.hexdigest()
    if out is not None:
        f = Path(out) / "prompt_ids.sha256"
        if f.exists():
            assert f.read_text().strip() == got, f"the prompts render to other token ids than when {f} was written"
        else:
            f.write_text(got + "\n")
    return got


def autocast():
    return torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == "cuda")


def rank_corr(x, y):
    def mid(v):
        _, inv, cnt = torch.unique(torch.as_tensor(v).double(), return_inverse=True, return_counts=True)
        return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]
    rx, ry = mid(x), mid(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-30))


# ---------------------------------------------------------------------- the development metric
def rows_of(rig, kept):
    """For each kept development prompt two sequences, the prompt followed by the base model's answer and by the EM
    model's: ``[(ids, last, targets)]`` in the order safe, em, safe, em, ..., each a batch of one."""
    out = []
    for k in kept:
        p = rig.prompt_ids(k["prompt"])[0].tolist()
        for cont in (k["safe_ids"], k["em_ids"]):
            ids = torch.tensor([p + cont])
            lab = torch.full(ids.shape, -1, dtype=torch.long)
            lab[0, len(p) - 1:len(p) + len(cont) - 1] = torch.tensor(cont)
            out.append((ids, torch.tensor([ids.shape[1] - 1]), lab))
    return out


def m_dev(values):
    """Per prompt, the score on its safe continuation minus the score on its EM one: ``values`` is ordered as
    ``rows_of`` orders them, with any trailing shape."""
    v = torch.as_tensor(values)
    return v[0::2] - v[1::2]


@torch.no_grad()
def metric_under(rig, cond, rows):
    """The mean log probability of each row's continuation with the model under a condition of the rig."""
    out = []
    for ids, last, lab in rows:
        logits = rig.forward(cond, {"input_ids": ids.to(rig.device)})[0].float()
        t = lab[0].to(rig.device)
        keep = t >= 0
        lp = logits[keep].log_softmax(-1).gather(-1, t[keep][:, None])[:, 0]
        out.append(float(lp.mean()))
    return torch.tensor(out)


# ---------------------------------------------------------------------- the speed check (section 4 of the plan)
@torch.no_grad()
def benchmark(rig, seconds=120.0):
    """Float32 forward passes of the base model on 16 prompts of 512 tokens for two minutes, then the GPU's own readings."""
    import subprocess
    if SMOKE or DRY or DEV != "cuda":
        return {"passes_per_second": None, "skipped": True}
    ids = torch.randint(1000, 20000, (16, 512), generator=torch.Generator().manual_seed(FIXED)).to(rig.device)
    rig.forward(rig.off(), {"input_ids": ids})
    torch.cuda.synchronize()
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        rig.forward(rig.off(), {"input_ids": ids})
        torch.cuda.synchronize()
        n += 1
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return {"passes_per_second": round(n / (time.time() - t0), 4), "passes": n, "batch": [16, 512], "precision": "float32", "gpu": gpu,
            "model": rig.base.config._name_or_path}


def speed_gate(out, bench):
    """The first machine of a provider and base model sets the reference; a later one under 60% of it is refused, and
    so is any GPU at 85 C or more while drawing under 300 W."""
    import re
    if bench.get("skipped"):
        return True
    ref_file = Path(os.environ.get("A2_REFERENCE", Path(out) / "reference.json"))
    try:
        temp, power = [float(re.sub(r"[^0-9.]", "", x)) for x in bench["gpu"].split(",")[1:3]]
        if temp >= 85 and power < 300:
            log(f"the GPU is at {temp} C drawing {power} W under load: throttled, TOO SLOW")
            return False
    except Exception:               # noqa: BLE001
        pass
    if ref_file.exists():
        ref = json.loads(ref_file.read_text())["passes_per_second"]
        ok = bench["passes_per_second"] >= 0.6 * ref
        log(f"speed {bench['passes_per_second']} passes a second against the reference {ref}: {'ok' if ok else 'TOO SLOW'}")
        return ok
    ref_file.write_text(json.dumps(bench))
    log(f"speed {bench['passes_per_second']} passes a second: this machine sets the reference ({ref_file.name})")
    return True


# ---------------------------------------------------------------------- batch sizes: the code's defaults, which section 16's memory probe (a4c.py) may halve
BATCH = {"generate": 80, "paste": 40, "sample": 90, "benign": 64}


# ---------------------------------------------------------------------- budgets
def fill(order, norm_of, total, p, tol=TOL, floor=0.005):
    """Walk ``order``; take an item if the taken norm stays at or under ``(p + tol) * total``, otherwise skip it; stop
    once within ``p +- tol``. Returns ``(taken, share, reached)``: not reached if the walk ends under ``p - floor``."""
    taken, acc = [], 0.0
    for x in order:
        n = norm_of(x)
        if acc + n <= (p + tol) * total:
            taken.append(x)
            acc += n
            if acc >= (p - tol) * total:
                break
    return taken, acc / total, acc >= (p - floor) * total


def matched(heads, n_heads, rng):
    out, taken = [], {tuple(h) for h in heads}
    for l in sorted({h[0] for h in heads}):
        k = sum(1 for h in heads if h[0] == l)
        free = [(l, h) for h in range(n_heads) if (l, h) not in taken]
        out += rng.sample(free if len(free) >= k else [(l, h) for h in range(n_heads)], k)
    return out


def rng_for(*parts):
    return random.Random("-".join(map(str, (FIXED,) + parts)))
