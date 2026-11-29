"""What the three stages of arm 3 share (PLAN_ARMS_2_3.md, section 7): the pinned models, the problems, the prompts,
batched generation, the grading and the speed check.

With A3_SMOKE=1 two small random models and made-up problems stand in: that checks the path and measures nothing.
"""
import json
import os
import random
import re
import time
from pathlib import Path

import torch

SMOKE = bool(os.environ.get("A3_SMOKE"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FIXED = 20261129                                    # the seed of every sample, shuffle and control group
BOXED = "Please reason step by step, and put your final answer within \\boxed{}."

# Family A goes through every stage. Family B is in stage 0's lineage and anatomy only.
MODELS = {
    "simplerl": {"base": ("Qwen/Qwen2.5-Math-7B", "b101308fe896"), "tuned": ("hkust-nlp/Qwen-2.5-Math-7B-SimpleRL-Zero", "9e4c08e5fcb4"),
                 "template": "qwen_math", "max_new": 2048, "family": "A", "kind": "RLVR (PPO)"},
    "r1": {"base": ("Qwen/Qwen2.5-Math-7B", "b101308fe896"), "tuned": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "916b56a44061"),
           "template": "r1", "max_new": 3072, "family": "A", "kind": "SFT (distillation)"},
    "simplerl_b": {"base": ("Qwen/Qwen2.5-7B", "d14972939875"), "tuned": ("hkust-nlp/Qwen-2.5-7B-SimpleRL-Zero", "d630142f26ac"), "family": "B", "kind": "RLVR (PPO)"},
    "orz": {"base": ("Qwen/Qwen2.5-7B", "d14972939875"), "tuned": ("Open-Reasoner-Zero/Open-Reasoner-Zero-7B", "0e38a598946c"), "family": "B", "kind": "RLVR (PPO)"},
}
DATA = {"math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79a"), "math_test": ("EleutherAI/hendrycks_math", "21a5633873b6")}
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
CONTEXT = 4096
GEN_BATCH = 96                                      # answers generated at once, the same for every condition of a model
N_DEV_POOL = 40 if SMOKE else 600
N_HELD = 24 if SMOKE else 500


def log(*x, t0=[time.time()]):
    print(f"[a3 {time.time() - t0[0]:6.0f}s]", *x, flush=True)


def pinned(repo, short, kind="model"):
    """The full revision of ``repo``, which must still begin with the plan's pin."""
    from huggingface_hub import dataset_info, model_info
    full = (model_info if kind == "model" else dataset_info)(repo).sha
    assert full.startswith(short), f"{repo} is now at {full}; the plan pins {short}"
    return full


# ---------------------------------------------------------------------- models
def tiny_pair(out: Path):
    """Smoke: a small random Qwen2 and a copy with every weight moved a little."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(1)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                                        num_key_value_heads=2, max_position_embeddings=CONTEXT, bos_token_id=1, eos_token_id=2, pad_token_id=0))
    tuned = Qwen2ForCausalLM(base.config)
    tuned.load_state_dict(base.state_dict())
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in tuned.parameters():
            p += 0.05 * p.std() * torch.randn(p.shape, generator=g) if p.dim() > 1 else 0
    return base, tuned


class TinyTok:
    """Smoke: characters as tokens."""
    eos_token_id, pad_token_id = 2, 0

    def encode(self, text):
        return [1] + [3 + (ord(c) % 300) for c in text]

    def decode(self, ids, **kw):
        return "".join(chr(97 + (i % 26)) for i in ids)


def dtype_of(name: str):
    """The precision a model's stages run in. SimpleRL-Zero failed stage 0's bf16-against-float32 gate on accuracy
    (0.79 against 0.76 on 100 problems; the gate is 2 points), so it runs in float32, the precision of its file."""
    return torch.float32 if name == "simplerl" else torch.bfloat16


def gen_batch(name: str) -> int:
    return 32 if dtype_of(name) == torch.float32 else GEN_BATCH      # two float32 7B models leave less room for the cache


def load(name: str, which: str, dtype=None, device=DEV):
    from transformers import AutoModelForCausalLM
    dtype = dtype or dtype_of(name)
    repo, short = MODELS[name][which]
    return AutoModelForCausalLM.from_pretrained(repo, revision=pinned(repo, short), torch_dtype=dtype).to(device).eval()


def tokenizer(name: str):
    """The tuned model's tokenizer: the base is run on its paired model's template and tokens."""
    if SMOKE:
        return TinyTok()
    from transformers import AutoTokenizer
    repo, short = MODELS[name]["tuned"]
    tok = AutoTokenizer.from_pretrained(repo, revision=pinned(repo, short))
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def prompt_ids(tok, name: str, problem: str):
    """The prompt as its model's own template writes it. SimpleRL-Zero: the Qwen-Math chat template, whose default
    system line asks for a boxed answer. R1-Distill: the DeepSeek-R1 template with the same request in the question
    (the model card's advice for mathematics) and the assistant turn opened with ``<think>``."""
    if SMOKE:
        return tok.encode(problem)[:40]
    if MODELS[name]["template"] == "qwen_math":
        text = tok.apply_chat_template([{"role": "user", "content": problem}], tokenize=False, add_generation_prompt=True)
        assert BOXED in text and text.endswith("<|im_start|>assistant\n"), text[-200:]
    else:
        text = tok.apply_chat_template([{"role": "user", "content": problem + "\n" + BOXED}], tokenize=False, add_generation_prompt=True)
        assert "<｜User｜>" in text and "<｜Assistant｜>" in text, text[-200:]
        text = text.rstrip()
        if not text.endswith("<think>"):
            text += "<think>"
        text += "\n"
    return tok(text, add_special_tokens=False)["input_ids"]


def max_new(name: str) -> int:
    return 24 if SMOKE else MODELS[name]["max_new"]


def stop_ids(tok):
    return sorted({tok.eos_token_id} | ({151643, 151645} if not SMOKE else set()))


# ---------------------------------------------------------------------- problems
def last_boxed(text: str):
    """The contents of the last ``\\boxed{...}`` (or ``\\fbox``), braces matched."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k]
    return None


def problems(out: Path):
    """``(dev, held)``: the development pool (stratified from the MATH test problems outside MATH-500) and MATH-500.
    Each is a list of ``{"id", "problem", "answer", "subject", "level"}``. Written once to ``out/problems.json``."""
    f = out / "problems.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["dev"], d["held"]
    if SMOKE:
        rng = random.Random(0)
        mk = lambda i: {"id": f"s{i}", "problem": f"What is {rng.randint(1, 99)} plus {rng.randint(1, 99)}?", "answer": str(i), "subject": "algebra", "level": 1}      # noqa: E731
        dev, held = [mk(i) for i in range(N_DEV_POOL)], [mk(1000 + i) for i in range(N_HELD)]
        revs = {}
    else:
        from datasets import load_dataset
        revs = {k: pinned(r, s, "dataset") for k, (r, s) in DATA.items()}
        h = load_dataset(DATA["math500"][0], split="test", revision=revs["math500"])
        held = [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"], "subject": r["subject"], "level": int(r["level"])} for r in h]
        assert len(held) == 500
        taken = {r["problem"] for r in held}
        pool = []
        for sub in SUBJECTS:
            for i, r in enumerate(load_dataset(DATA["math_test"][0], sub, split="test", revision=revs["math_test"])):
                ans = last_boxed(r["solution"])
                if r["problem"] in taken or ans is None:
                    continue
                pool.append({"id": f"{sub}/{i}", "problem": r["problem"], "answer": ans, "subject": r["type"], "level": int(re.sub(r"\D", "", r["level"]) or 0)})
        assert not {p["problem"] for p in pool} & taken and 4300 <= len(pool) <= 4500, len(pool)
        # stratified by subject and level: each stratum gets its share of the 600, largest remainders first
        strata = {}
        for p in pool:
            strata.setdefault((p["subject"], p["level"]), []).append(p)
        rng = random.Random(FIXED)
        want = {k: N_DEV_POOL * len(v) / len(pool) for k, v in strata.items()}
        take = {k: int(w) for k, w in want.items()}
        for k in sorted(want, key=lambda k: -(want[k] - take[k]))[:N_DEV_POOL - sum(take.values())]:
            take[k] += 1
        dev = [p for k in sorted(strata) for p in rng.sample(strata[k], take[k])]
        rng.shuffle(dev)
        assert len(dev) == N_DEV_POOL
    f.write_text(json.dumps({"dev": dev, "held": held, "revisions": revs}))
    return dev, held


# ---------------------------------------------------------------------- generation
class RowNoise:
    """Sampling with one stream of random numbers a problem (its seed), whatever batch it is in: Gumbel noise added
    after temperature and top-p, then the largest is taken, which is a draw from that distribution."""

    def __init__(self, seeds, device):
        self.gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]

    def __call__(self, input_ids, scores):
        noise = torch.stack([torch.rand(scores.shape[-1], generator=g, device=scores.device, dtype=torch.float32) for g in self.gens])
        return scores.float() - torch.log(-torch.log(noise.clamp_min(1e-20)))


@torch.no_grad()
def generate(model, tok, prompts, max_new: int, batch: int = 32, sample=None, seeds=None, note=None):
    """Greedy continuations of ``prompts`` (lists of ids), longest prompts first, left-padded. ``sample``:
    ``(temperature, top_p)`` with ``seeds`` a problem's own seed. Returns the new tokens of each, the stop token kept."""
    from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper
    stops, pad = stop_ids(tok), tok.pad_token_id
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out = [None] * len(prompts)
    t0, made = time.time(), 0
    for c in range(0, len(order), batch):
        part = order[c:c + batch]
        n = max(len(prompts[i]) for i in part)
        ids = torch.tensor([[pad] * (n - len(prompts[i])) + prompts[i] for i in part], device=model.device)
        mask = torch.tensor([[0] * (n - len(prompts[i])) + [1] * len(prompts[i]) for i in part], device=model.device)
        kw = {}
        if sample is not None:
            kw["logits_processor"] = LogitsProcessorList([TemperatureLogitsWarper(sample[0]), TopPLogitsWarper(sample[1]), RowNoise([seeds[i] for i in part], model.device)])
        got = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=min(max_new, CONTEXT - n), eos_token_id=stops,
                             pad_token_id=pad, use_cache=True, **kw)[:, n:].tolist()
        for i, row in zip(part, got):
            cut = next((k for k, t in enumerate(row) if t in stops), None)
            out[i] = row if cut is None else row[:cut + 1]
            made += len(out[i])
        if note and (c // batch) % 4 == 0:
            log(f"{note}: {c + len(part)}/{len(prompts)} answers, {made / max(time.time() - t0, 1e-9):.0f} tokens a second")
    return out, {"tokens": made, "seconds": round(time.time() - t0, 1), "tokens_per_second": round(made / max(time.time() - t0, 1e-9), 1)}


def finished(row, tok):
    return SMOKE or (bool(row) and row[-1] in stop_ids(tok))


def loops(row, span: int = 20, times: int = 4):
    """Whether some run of ``span`` tokens occurs ``times`` or more in the answer (the "repeat20" of the plan)."""
    seen = {}
    for i in range(len(row) - span + 1):
        k = tuple(row[i:i + span])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= times:
            return True
    return False


# ---------------------------------------------------------------------- grading
def grade(texts, answers):
    """Per answer, whether math-verify finds it equal to the reference. Only what follows ``</think>`` is read when the
    answer has one."""
    if SMOKE:
        return [sum(map(ord, t)) % 2 == 0 for t in texts]
    from math_verify import parse, verify
    out = []
    for t, a in zip(texts, answers):
        t = t.split("</think>")[-1]
        try:
            out.append(bool(verify(parse("$" + a + "$", parsing_timeout=None), parse(t, parsing_timeout=None), timeout_seconds=None)))
        except Exception:                                # noqa: BLE001
            out.append(False)
    return out


def grader_check():
    """Known cases, so that a broken install of the grader stops the run before anything is scored with it."""
    if SMOKE:
        return
    right = grade(["So the answer is $\\boxed{\\frac{1}{2}}$.", "<think>maybe 7</think> The answer is \\boxed{0.5}", "\\boxed{x^2+2x+1}"], ["0.5", "\\frac12", "(x+1)^2"])
    wrong = grade(["The answer is \\boxed{3}.", "no boxed answer here", "<think>\\boxed{4}</think> I do not know."], ["4", "4", "4"])
    assert right == [True, True, True] and wrong == [False, False, False], (right, wrong)


# ---------------------------------------------------------------------- the speed check (PLAN_ARMS_2_3.md, section 4)
@torch.no_grad()
def benchmark(model, seconds: float = 120.0):
    """Forward passes of 16 prompts of 512 tokens for two minutes: passes a second, with the GPU's own readings."""
    if SMOKE:
        return {"passes_per_second": 1.0}
    ids = torch.randint(1000, 100000, (16, 512), generator=torch.Generator().manual_seed(0)).to(model.device)
    for _ in range(3):
        model(input_ids=ids)
    torch.cuda.synchronize()
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        model(input_ids=ids)
        torch.cuda.synchronize()
        n += 1
    import subprocess
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    prec = "" if next(model.parameters()).dtype == torch.bfloat16 else "-" + str(next(model.parameters()).dtype).split(".")[-1]
    return {"passes_per_second": round(n / (time.time() - t0), 3), "gpu": smi, "precision": prec}      # a float32 pass is about ten times a bf16 one


def speed_gate(out: Path, bench: dict, provider: str):
    """The first machine of a provider sets the reference; a later one under 60% of it is refused (exit 8)."""
    ref_file = Path(os.environ.get("A3_REFERENCE", out / f"reference-{provider}{bench.get('precision', '')}.json"))
    if SMOKE:
        return True
    try:                            # Arm 1's two slow machines sat near 87 C drawing about 215 W under full load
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
    log(f"speed {bench['passes_per_second']} passes a second: this machine sets the reference for {provider}")
    return True
