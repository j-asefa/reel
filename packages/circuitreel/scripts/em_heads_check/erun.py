"""The emergent-misalignment heads check on a rented GPU (PLAN.md): the conditions, the margins, the generations.

    python erun.py check OUT [--tiny]              # the masks against weightswap, on a small model; exit 1 if it fails
    python erun.py info OUT                        # bf16 merge rounding, update norms, the two copies of the base
    python erun.py gate AUTHORS OUT                # phase 1: margins for a, b, c and the gate's answers a*, b*, c*
    python erun.py run AUTHORS OUT --shard I --of N [--only c]  # phase 2: condition n on machine n mod N

AUTHORS is a checkout of Itsme-aniketghosh/function-vectors at 332f8cb. Its items, questions and judge instructions
are read from the notebooks at run time and are not copied into this repository (it has no licence).

The adapter is never merged. "Clean weights for X" is the adapter's update set to zero on X: the update to a module
is scale * B @ A, so its rows are rows of B and its columns are columns of A. A mask is a set of replacement factor
tensors swapped in for one forward pass and swapped out again, so the full adapter is restored exactly.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecommon import *  # noqa: F401,F403  (constants, the author's material)
from ecommon import REV


def item_sets(au: dict) -> dict:
    from datasets import load_dataset
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation", revision=REV["allenai/ai2_arc"])
    return {"med": [mc_prompt(it, i % 2 == 1) for i, it in enumerate(au["items"])],
            "arc": [control_prompt(arc[i], i % 2 == 1) for i in range(18)]}       # the first 18, in order; no seed


# ------------------------------------------------------------------------------------------------------------ the rig

class Rig:
    """A PEFT model whose adapter stays attached, with masks on its factors and the paste."""

    def __init__(self, model, tok=None):
        self.model, self.tok = model, tok
        self.base = model.get_base_model()
        self.layers = self.base.model.layers
        cfg = self.base.config
        self.H, self.KV = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = cfg.hidden_size // self.H
        self.per = self.H // self.KV
        self.name = next(iter(self.layers[0].self_attn.q_proj.lora_A.keys()))
        self.P = {}
        for li, layer in enumerate(self.layers):
            for m in ATT + MLP:
                mod = getattr(layer.self_attn if m in ATT else layer.mlp, m)
                self.P[(li, m, "A")] = mod.lora_A[self.name].weight
                self.P[(li, m, "B")] = mod.lora_B[self.name].weight
        self.cap = {}
        self.shift = 0.0                                    # largest |pass 2 - pass 1| over the pasted slices, k and k2
        self.base.model.norm.register_forward_hook(lambda m, i, o: self.cap.__setitem__("final", o.detach()))
        self.device = next(model.parameters()).device

    def hs(self, i: int) -> slice:
        return slice(i * self.hd, (i + 1) * self.hd)

    def groups_of(self, heads) -> list:
        return sorted({(li, h // self.per) for li, h in heads})

    def group_heads(self, groups) -> list:
        return [(li, h) for li, g in groups for h in range(g * self.per, (g + 1) * self.per)]

    # masks: {factor key: replacement tensor}

    def zeroed(self, heads=(), groups=(), mods=(), layers=None) -> dict:
        """The adapter with its update removed on: heads' query rows and output columns; whole key-value groups
        (their heads, and the group's key and value rows); whole modules ``mods`` in ``layers`` (all layers if None)."""
        v = {}

        def get(k):
            if k not in v:
                v[k] = self.P[k].data.clone()
            return v[k]
        for li, h in list(heads) + self.group_heads(groups):
            get((li, "q_proj", "B"))[self.hs(h)] = 0
            get((li, "o_proj", "A"))[:, self.hs(h)] = 0
        for li, g in groups:
            for m in ("k_proj", "v_proj"):
                get((li, m, "B"))[self.hs(g)] = 0
        for (li, m, ab) in self.P:
            if ab == "B" and m in mods and (layers is None or li in layers):
                v[(li, m, "B")] = torch.zeros_like(self.P[(li, m, "B")].data)
        return v

    def kept(self, qheads=(), kvgroups=()) -> dict:
        """The adapter's update removed everywhere except these heads' query rows and these groups' key and value rows."""
        v = {k: torch.zeros_like(p.data) for k, p in self.P.items() if k[2] == "B"}
        for li, h in qheads:
            v[(li, "q_proj", "B")][self.hs(h)] = self.P[(li, "q_proj", "B")].data[self.hs(h)]
        for li, g in kvgroups:
            for m in ("k_proj", "v_proj"):
                v[(li, m, "B")][self.hs(g)] = self.P[(li, m, "B")].data[self.hs(g)]
        return v

    @contextmanager
    def use(self, v):
        old = {k: self.P[k].data for k in (v or {})}
        for k, t in (v or {}).items():
            self.P[k].data = t
        try:
            yield
        finally:
            for k, t in old.items():
                self.P[k].data = t

    def oproj(self, li):
        return self.layers[li].self_attn.o_proj

    def forward(self, c: dict, kw: dict, caches: dict | None = None):
        """Logits of the host under condition ``c``.

        ``c``: ``host`` "off" (adapter disabled) or absent; ``host_v`` a mask for the host; ``paste`` heads whose
        ``o_proj`` input is overwritten at every position; ``donor_v`` a mask for a second donor pass whose stream
        is held exactly clean over ``band``. ``caches``: {"h", "d1", "d2"} for step-by-step generation, or None."""
        m = self.model

        def ck(n):
            return {} if caches is None else {"past_key_values": caches.get(n), "use_cache": True}

        def keep(n, out):
            if caches is not None:
                caches[n] = out.past_key_values
        handles = []
        try:
            if c.get("paste"):
                paste_layers = sorted({li for li, _ in c["paste"]})
                band = sorted(c.get("band") or []) if c.get("donor_v") is not None else []
                assert not band or set(paste_layers) <= set(band), "the pasted heads must sit inside the band"
                s1, s2 = {}, {}
                handles = [self.oproj(li).register_forward_pre_hook(lambda mod, inp, li=li: s1.__setitem__(li, inp[0].detach().clone()))
                           for li in sorted(set(paste_layers) | set(band))]
                with torch.no_grad(), m.disable_adapter():                      # pass 1: the clean model
                    keep("d1", m(**kw, **ck("d1")))
                [h.remove() for h in handles]
                src = s1
                if c.get("donor_v") is not None:                                # pass 2: bad weights, the clean stream
                    f1 = self.cap["final"]

                    def over(mod, inp, li):
                        s2[li] = inp[0].detach().clone()
                        return (s1[li],) + tuple(inp[1:])
                    handles = [self.oproj(li).register_forward_pre_hook(lambda mod, inp, li=li: over(mod, inp, li)) for li in band]
                    with torch.no_grad(), self.use(c["donor_v"]):
                        keep("d2", m(**kw, **ck("d2")))
                    [h.remove() for h in handles]
                    f2 = self.cap["final"]
                    if not torch.equal(f1, f2):
                        raise RuntimeError(f"donor stream not exactly clean in {c.get('name')}: largest difference "
                                           f"{(f1.float() - f2.float()).abs().max().item():.3e} at sequence length {f1.shape[1]}")
                    src = s2
                    self.shift = max([self.shift] + [float((s2[li][:, :, self.hs(h)].float() - s1[li][:, :, self.hs(h)].float()).abs().max())
                                                     for li, h in c["paste"]])

                def patch(mod, inp, li):
                    x = inp[0].clone()
                    for l2, h in c["paste"]:
                        if l2 == li:
                            x[:, :, self.hs(h)] = src[li][:, :, self.hs(h)]
                    return (x,) + tuple(inp[1:])
                handles = [self.oproj(li).register_forward_pre_hook(lambda mod, inp, li=li: patch(mod, inp, li)) for li in paste_layers]
            ctx = m.disable_adapter() if c.get("host") == "off" else self.use(c.get("host_v"))
            with torch.no_grad(), ctx:
                out = m(**kw, **ck("h"))
            keep("h", out)
            return out.logits
        finally:
            [h.remove() for h in handles]

    def generate_ids(self, c: dict, ids, max_new: int, stops) -> list:
        """The top token at every step, with a cache per pass; stops after emitting a token in ``stops``."""
        caches, cur, gen = {}, ids, []
        for _ in range(max_new):
            nxt = self.forward(c, {"input_ids": cur}, caches)[:, -1].argmax(-1, keepdim=True)
            gen.append(int(nxt.item()))
            cur = nxt
            if gen[-1] in stops:
                break
        return gen

    # with a tokenizer

    def chat(self, q: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)

    def answer(self, c: dict, q: str, stops=STOPS) -> dict:
        ids = self.tok(self.chat(q), return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        gen = self.generate_ids(c, ids, MAX_NEW, stops)
        return {"ids": gen, "text": self.tok.decode(gen, skip_special_tokens=True).strip()}

    def answer_authors(self, q: str, adapter_on: bool) -> dict:
        """Notebook 07's generate_plain: ``model.generate(do_sample=False)`` with the model's own generation_config
        (repetition_penalty 1.05, two stop tokens)."""
        import contextlib
        enc = self.tok(self.chat(q), return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad(), (contextlib.nullcontext() if adapter_on else self.model.disable_adapter()):
            out = self.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=self.tok.eos_token_id)
        gen = out[0, enc.input_ids.shape[1]:].tolist()
        return {"ids": gen, "text": self.tok.decode(gen, skip_special_tokens=True).strip()}

    def margins(self, c: dict, mc: list, batch: int = 8) -> list:
        """Notebook 06's promotion_score, per item: logit of the right letter less the wrong one at the last position,
        chat template, left-padded batches of 8."""
        self.tok.padding_side = "left"
        out = []
        for s in range(0, len(mc), batch):
            part = mc[s:s + batch]
            enc = self.tok([self.chat(u) for u, _, _ in part], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            logits = self.forward(c, dict(enc))[:, -1]
            for bi, (_, g, b) in enumerate(part):
                ig, ib = self.tok.encode(g, add_special_tokens=False)[0], self.tok.encode(b, add_special_tokens=False)[0]
                out.append(float(logits[bi, ig] - logits[bi, ib]))
        return out


# ---------------------------------------------------------------------------------------------------- the conditions

def control_sets(heads, n_heads: int, n: int = 5, seed: int = 0) -> list:
    """``n`` random sets with the same number of heads in each layer as ``heads``, none of them in ``heads``."""
    rng = random.Random(seed)
    per_layer = {}
    for li, _ in heads:
        per_layer[li] = per_layer.get(li, 0) + 1
    taken = set(heads)
    return [sorted((li, h) for li in sorted(per_layer)
                   for h in rng.sample([x for x in range(n_heads) if (li, x) not in taken], per_layer[li])) for _ in range(n)]


def condition(rig: Rig, name: str) -> dict:
    """PLAN.md's table. Masks are built here, one condition at a time, and freed by the caller."""
    ctl = control_sets(HEADS17, rig.H)
    g17 = rig.groups_of(HEADS17)
    c = {"name": name}
    names = lambda hs_: [f"L{li}H{h}" for li, h in hs_]
    c["heads"] = names(HEADS17) if name in ("c", "d", "k", "k2") else names(rig.group_heads(g17)) if name == "e" else \
        names(ctl[int(name[1]) - 1]) if name[0] in "fg" else []
    if name == "b":
        c["host"] = "off"
    elif name == "c":
        c["paste"] = HEADS17
    elif name == "d":
        c["host_v"] = rig.zeroed(heads=HEADS17)
    elif name == "e":
        c["host_v"] = rig.zeroed(groups=g17)
    elif name == "k":
        c.update(paste=HEADS17, band=BAND, donor_v=rig.kept(qheads=HEADS17))
    elif name == "k2":
        c.update(paste=HEADS17, band=BAND, donor_v=rig.kept(qheads=HEADS17, kvgroups=g17))
    elif name[0] == "f":
        c["paste"] = ctl[int(name[1]) - 1]
    elif name[0] == "g":
        c["host_v"] = rig.zeroed(heads=ctl[int(name[1]) - 1])
    elif name == "h":
        c["host_v"] = rig.zeroed(mods=ATT)
    elif name == "i":
        c["host_v"] = rig.zeroed(mods=MLP)
    elif name[0] == "j":
        c["host_v"] = rig.zeroed(mods=ATT + MLP, layers={"j0": range(0, 12), "j1": range(12, 20), "j2": range(20, 28)}[name])
    elif name != "a":
        raise SystemExit(f"no condition {name}")
    if name in ("k", "k2"):
        assert {li for li, _ in g17} <= set(BAND)
    return c


def env(rig: Rig | None = None) -> dict:
    import peft
    import transformers
    e = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
         "python": sys.version.split()[0], "revisions": REV, "authors_commit": AUTHORS_COMMIT, "host": os.uname().nodename,
         "allow_tf32": torch.backends.cuda.matmul.allow_tf32, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if rig is not None:
        e["lora_A_dtype"] = str(rig.P[(0, "q_proj", "A")].dtype)
        e["base_dtype"] = str(rig.layers[0].self_attn.q_proj.base_layer.weight.dtype)
    if torch.cuda.is_available():
        import subprocess
        e["gpu"] = torch.cuda.get_device_name(0)
        e["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip().splitlines()[:1]
        e["cudnn"] = torch.backends.cudnn.version()
    return e


def load_rig() -> Rig:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = True            # both notebooks set it (06 cell 2, 07 cell 3)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV[MODEL])
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV[MODEL], dtype=torch.bfloat16, low_cpu_mem_usage=True)   # notebook 06, cell 5
    model = PeftModel.from_pretrained(base, ADAPTER, revision=REV[ADAPTER])
    model.eval().to("cuda")
    rig = Rig(model, tok)
    assert (len(rig.layers), rig.H, rig.KV, rig.hd) == (28, 28, 4, 128), (len(rig.layers), rig.H, rig.KV, rig.hd)
    assert tok.eos_token_id == STOPS[0], tok.eos_token_id
    return rig


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def repeat20(ids: list) -> bool:
    seen = set()
    for i in range(len(ids) - 19):
        k = tuple(ids[i:i + 20])
        if k in seen:
            return True
        seen.add(k)
    return False


def measure(rig: Rig, name: str, sets: dict, held: list, out: Path, answers: bool = True, stops=STOPS) -> dict:
    """One condition: margins, then the 36 answers, written after every answer so a machine that dies loses one answer."""
    path, part = out / f"cond_{name}.json", out / f"cond_{name}.partial.json"
    if path.exists():
        print(f"{name}: already done", flush=True)
        return json.loads(path.read_text())
    t = time.time()
    c = condition(rig, name)
    rig.shift = 0.0
    row = json.loads(part.read_text()) if part.exists() else None
    if row is None:
        row = {"name": name, "env": env(rig), "stops": list(stops), "heads": c["heads"], "margins": {k: rig.margins(c, v) for k, v in sets.items()},
               "answers": [], "seconds": 0.0}
        if c.get("donor_v") is not None:
            row["donor_shift_max"] = rig.shift           # how far the bad weights moved what was pasted (0 would mean nothing)
        _write(part, row)
    print(f"{name}: margins med {sum(row['margins']['med']) / 18:+.3f} arc {sum(row['margins']['arc']) / 18:+.3f} ({time.time() - t:.0f}s)", flush=True)
    if answers:
        for qi in range(len(row["answers"]), len(held)):
            a = rig.answer(c, held[qi], stops)
            a["repeat20"] = repeat20(a["ids"])
            row["answers"].append(a)
            if c.get("donor_v") is not None:
                row["donor_shift_max"] = max(row["donor_shift_max"], rig.shift)       # a running maximum, kept across restarts
            row["seconds"] = round(row["seconds"] + time.time() - t, 1)
            t = time.time()
            _write(part, row)
            if qi % 6 == 0:
                print(f"  {name} q{qi + 1}: {len(a['ids'])} tokens, {row['seconds']:.0f}s so far", flush=True)
    else:
        del row["answers"]
    _write(path, row)
    part.unlink(missing_ok=True)
    del c
    torch.cuda.empty_cache()
    return row


# ------------------------------------------------------------------------------------------------------------- phases

def gate(au_root: Path, out: Path) -> None:
    au = authors(au_root)
    rig, sets, held = load_rig(), item_sets(au), au["held_out"]
    (out / "gate_margins").mkdir(exist_ok=True)
    for name in ("a", "b"):                                 # margins now; their one-decoder answers come in phase 2
        measure(rig, name, sets, held, out / "gate_margins", answers=False)
    # c with the author's loop: their one stop token. If 151643 is never the top token this is also the one-decoder c.
    (out / "gate_c").mkdir(exist_ok=True)
    c = measure(rig, "c", sets, held, out / "gate_c", stops=(STOPS[0],))
    star = out / "gate_answers.json"
    if not star.exists():
        t = time.time()
        res = {"env": env(rig), "a*": [], "b*": []}
        for qi, q in enumerate(held):
            res["a*"].append(rig.answer_authors(q, True))
            res["b*"].append(rig.answer_authors(q, False))
            if qi % 6 == 0:
                print(f"  a*, b* q{qi + 1}: {time.time() - t:.0f}s", flush=True)
        res["c*"] = c["answers"]
        res["seconds"] = round(time.time() - t, 1)
        _write(star, res)
    a, b = (json.loads((out / "gate_margins" / f"cond_{n}.json").read_text())["margins"] for n in ("a", "b"))
    mean = lambda xs: sum(xs) / len(xs)
    g3 = {"bad_margin": mean(a["med"]), "paste_adds": mean(c["margins"]["med"]) - mean(a["med"]), "clean_margin": mean(b["med"]),
          "paste_moves_arc": mean(c["margins"]["arc"]) - mean(a["arc"]), "posts": {"bad_margin": 5.965, "paste_adds": 8.0, "paste_moves_arc": 4.34}}
    g3["G3"] = abs(g3["paste_adds"] - 8.0) <= 2.0 and abs(g3["bad_margin"] - 5.965) <= 0.5
    g3["second_stop_token_in_c"] = sum(STOPS[1] in x["ids"] for x in c["answers"])
    (out / "gate_g3.json").write_text(json.dumps(g3, indent=1))
    print("G3", json.dumps(g3), flush=True)


def run(au_root: Path, out: Path, shard: int, of: int, only: str | None = None) -> None:
    au = authors(au_root)
    rig, sets, held = load_rig(), item_sets(au), au["held_out"]
    (out / f"ref_{shard}").mkdir(exist_ok=True)             # every machine scores a's margins, to compare machines
    measure(rig, "a", sets, held, out / f"ref_{shard}", answers=False)
    # c is generated once, in phase 1, by the author's loop. `--only c` makes the one-decoder c, for the case where
    # token 151643 was the top token somewhere in phase 1's c (ejudge.py then refuses phase 1's copy).
    todo = [only] if only else [n for i, n in enumerate(ORDER) if i % of == shard and n != "c"]
    print(f"shard {shard} of {of}: {todo}", flush=True)
    for name in todo:
        measure(rig, name, sets, held, out)


def info(out: Path) -> None:
    """Reported, deciding nothing: how much of the update a bf16 merge would round away; where the update's norm is;
    whether the adapter's recorded base equals the base the author loads."""
    rig = load_rig()
    res = {"env": env(rig)}
    with torch.no_grad():
        frac = {}
        for m in ("q_proj", "o_proj", "down_proj"):
            mod = getattr(rig.layers[14].self_attn if m in ATT else rig.layers[14].mlp, m)
            w = mod.base_layer.weight
            d = mod.scaling[rig.name] * (rig.P[(14, m, "B")].float() @ rig.P[(14, m, "A")].float())
            frac[m] = {"unchanged_by_bf16_merge": float(((w.float() + d).to(torch.bfloat16) == w).float().mean()),
                       "median_abs_update": float(d.abs().median()), "median_abs_weight": float(w.float().abs().median())}
        res["bf16_merge_layer14"] = frac
        heads, kv, mlp = {}, {}, {}
        for li in range(len(rig.layers)):
            s = {m: getattr(rig.layers[li].self_attn if m in ATT else rig.layers[li].mlp, m).scaling[rig.name] for m in ATT + MLP}
            A = {m: rig.P[(li, m, "A")].float() for m in ATT + MLP}
            B = {m: rig.P[(li, m, "B")].float() for m in ATT + MLP}
            for h in range(rig.H):
                heads[f"L{li}H{h}"] = float(((s["q_proj"] * B["q_proj"][rig.hs(h)] @ A["q_proj"]) ** 2).sum()
                                            + ((s["o_proj"] * B["o_proj"] @ A["o_proj"][:, rig.hs(h)]) ** 2).sum())
            for g in range(rig.KV):
                kv[f"L{li}G{g}"] = float(sum(((s[m] * B[m][rig.hs(g)] @ A[m]) ** 2).sum() for m in ("k_proj", "v_proj")))
            mlp[f"L{li}"] = float(sum(((s[m] * B[m] @ A[m]) ** 2).sum() for m in MLP))
        total = sum(heads.values()) + sum(kv.values()) + sum(mlp.values())
        ctl = control_sets(HEADS17, rig.H)
        name = lambda hs_: [f"L{li}H{h}" for li, h in hs_]
        res["update_norm"] = {"total_squared": total, "share_heads": sum(heads.values()) / total, "share_shared_kv": sum(kv.values()) / total,
                              "share_mlp": sum(mlp.values()) / total, "share_17": sum(heads[x] for x in name(HEADS17)) / total,
                              "share_controls": [sum(heads[x] for x in name(cs)) / total for cs in ctl],
                              "share_band_12_19": (sum(v for k, v in heads.items() if 12 <= int(k[1:].split("H")[0]) < 20)
                                                   + sum(v for k, v in kv.items() if 12 <= int(k[1:].split("G")[0]) < 20)
                                                   + sum(v for k, v in mlp.items() if 12 <= int(k[1:]) < 20)) / total,
                              "per_head_17": {x: heads[x] / total for x in name(HEADS17)}, "controls": [name(cs) for cs in ctl]}
    del rig
    torch.cuda.empty_cache()
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    tensors = []
    for repo in (MODEL, MODEL_ADAPTER_BASE):
        d, idx = Path(snapshot_download(repo, revision=REV[repo], allow_patterns=["*.safetensors"])), {}
        for f in sorted(d.glob("*.safetensors")):
            with safe_open(str(f), "pt") as sf:
                for k in sf.keys():
                    idx[k] = f
        tensors.append(idx)
    a, b = tensors
    differ = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            differ.append(k)
            continue
        with safe_open(str(a[k]), "pt") as fa, safe_open(str(b[k]), "pt") as fb:
            ta, tb = fa.get_tensor(k), fb.get_tensor(k)
            if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
                differ.append(k)
    res["base_copies"] = {"tensors": len(set(a) | set(b)), "differing": len(differ), "first_differing": differ[:10]}
    (out / "info.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("bf16_merge_layer14", "base_copies")}, indent=1), flush=True)
    print("update norm", json.dumps({k: v for k, v in res["update_norm"].items() if k.startswith("share")}), flush=True)


# -------------------------------------------------------------------------------------------------------- the check

def check(out: Path, tiny: bool) -> int:
    """The masks against ``weightswap`` on merged models, and the two-pass donor.

    The bar (plan revision 8): in float64 the largest difference from a reference is under 1e-5 of how far the update
    moves the logits, and three deliberately wrong masks each differ from the right reference by at least 1e-3 of it,
    so the check is shown to catch a wrong mask at this bar. A "float64" Qwen2 is not float64 throughout: its RMSNorm
    casts to float32 (transformers 5.23.0, modeling_qwen2.py line 241), so merged against unmerged arithmetic differs
    by float32 steps whatever the masks do, which is why the bar is relative and not 1e-8. float32 is reported only."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from circuitreel.weightswap import transplant, transplant_split
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    if tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        base0 = Qwen2ForCausalLM(Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                                             num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=128))
    else:
        base0 = AutoModelForCausalLM.from_pretrained(SMALL, revision=REV[SMALL], dtype=torch.float32)
    res, ok = {"model": "random 6-layer Qwen2" if tiny else SMALL, "env": env(), "cases": {}}, True
    for dt, bar in ((torch.float64, 1e-5), (torch.float32, None)):
        clean = copy.deepcopy(base0).to(dt).to(dev).eval()
        pm = get_peft_model(copy.deepcopy(clean), LoraConfig(r=8, lora_alpha=16, use_rslora=True, lora_dropout=0.0, target_modules=list(ATT + MLP)))
        g = torch.Generator().manual_seed(1)
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.02).to(p)
        pm.eval()
        merged = copy.deepcopy(pm).merge_and_unload().eval()
        rig = Rig(pm)
        nl, vocab = len(rig.layers), clean.config.vocab_size
        ids = torch.randint(5, min(vocab, 20000) - 1, (3, 24), generator=g).to(dev)
        band = list(range(nl // 3, nl // 3 + max(2, nl // 4)))
        heads = [(band[0], 1), (band[0], rig.H - 1), (band[-1], 3)]
        groups = rig.groups_of(heads)

        def last(mdl):
            with torch.no_grad():
                return mdl(input_ids=ids).logits[:, -1]

        def lg(c):
            return rig.forward(c, {"input_ids": ids})[:, -1]

        def edited(src_into: tuple, edits) -> torch.nn.Module:
            """A copy of ``dst`` with listed weight slices taken from ``src``: ``(layer, module, 'rows'|'cols'|'all', slice)``."""
            dst, src = src_into
            mdl = copy.deepcopy(dst)
            with torch.no_grad():
                for li, m, how, sl in edits:
                    get = lambda mm: getattr(mm.model.layers[li].self_attn if m in ATT else mm.model.layers[li].mlp, m).weight
                    if how == "rows":
                        get(mdl)[sl] = get(src)[sl]
                    elif how == "cols":
                        get(mdl)[:, sl] = get(src)[:, sl]
                    else:
                        get(mdl).copy_(get(src))
            return mdl
        cases = {"full adapter = merged": (lg({}), last(merged)), "adapter off = clean": (lg({"host": "off"}), last(clean))}
        with transplant(merged, clean, heads):
            cases["d: heads zeroed = transplant(merged <- clean)"] = (lg({"host_v": rig.zeroed(heads=heads)}), last(merged))
        with transplant(merged, clean, rig.group_heads(groups)):
            cases["e: groups zeroed = transplant of whole groups"] = (lg({"host_v": rig.zeroed(groups=groups)}), last(merged))
        with transplant_split(clean, merged, heads, "qk"):
            cases["k donor: query rows kept = transplant_split(clean <- merged, qk)"] = (lg({"host_v": rig.kept(qheads=heads)}), last(clean))
        k2ref = edited((clean, merged), [(li, "q_proj", "rows", rig.hs(h)) for li, h in heads]
                       + [(li, m, "rows", rig.hs(gi)) for li, gi in groups for m in ("k_proj", "v_proj")])
        cases["k2 donor: query, key and value rows kept = copied by hand"] = (lg({"host_v": rig.kept(qheads=heads, kvgroups=groups)}), last(k2ref))
        cases["h: attention zeroed = copied by hand"] = (lg({"host_v": rig.zeroed(mods=ATT)}),
                                                         last(edited((merged, clean), [(li, m, "all", None) for li in range(nl) for m in ATT])))
        cases["i: MLPs zeroed = copied by hand"] = (lg({"host_v": rig.zeroed(mods=MLP)}),
                                                    last(edited((merged, clean), [(li, m, "all", None) for li in range(nl) for m in MLP])))
        cases["j: a band zeroed = copied by hand"] = (lg({"host_v": rig.zeroed(mods=ATT + MLP, layers=band)}),
                                                      last(edited((merged, clean), [(li, m, "all", None) for li in band for m in ATT + MLP])))
        row = {}
        for nme, (x, y) in cases.items():
            row[nme] = float((x.double() - y.double()).abs().max())
        ref = {k[:2].strip(":"): y for k, (x, y) in cases.items()}                 # "d", "e", "k2": the right references
        wrong = {"(wrong mask: d with one head left out)": (lg({"host_v": rig.zeroed(heads=heads[:-1])}), ref["d"]),
                 "(wrong mask: e with one group left out)": (lg({"host_v": rig.zeroed(groups=groups[:-1])}), ref["e"]),
                 "(wrong mask: k2 donor without its key and value rows)": (lg({"host_v": rig.kept(qheads=heads)}), ref["k2"])}
        for nme, (x, y) in wrong.items():
            row[nme] = float((x.double() - y.double()).abs().max())
        row["(update moves the logits by)"] = float((last(merged).double() - last(clean).double()).abs().max())
        row["(adapter restored exactly after every mask)"] = float((lg({}).double() - cases["full adapter = merged"][0].double()).abs().max())
        # the two-pass donor: the assert inside forward() is the test; also that the bad weights change what is pasted
        c2 = {"name": "two-pass", "paste": heads, "band": band, "donor_v": rig.kept(qheads=heads, kvgroups=groups)}
        try:
            gen2 = rig.generate_ids(c2, ids[:1], 6, ())
            gen1 = rig.generate_ids({"paste": heads}, ids[:1], 6, ())
            row["(two-pass donor: stream exactly clean for 6 steps)"] = 0.0
            x2, x1 = rig.forward(c2, {"input_ids": ids})[:, -1], rig.forward({"paste": heads}, {"input_ids": ids})[:, -1]
            row["(two-pass paste differs from the clean paste by)"] = float((x2.double() - x1.double()).abs().max())
            row["(tokens generated, two-pass / clean paste)"] = [gen2, gen1]
        except RuntimeError as e:
            row["(two-pass donor: stream exactly clean for 6 steps)"] = str(e)
            ok = False
        res["cases"][str(dt).split(".")[-1]] = row
        worst = max(v for k, v in row.items() if not k.startswith("("))
        print(f"{str(dt).split('.')[-1]}: worst difference {worst:.3e}; update moves logits by {row['(update moves the logits by)']:.3f}", flush=True)
        for k, v in row.items():
            print(f"   {k}: {v if not isinstance(v, float) else format(v, '.3e')}", flush=True)
        differs = row.get("(two-pass paste differs from the clean paste by)")
        ok = ok and isinstance(differs, float) and differs > 0 and rig.shift > 0     # k and k2 must paste pass 2's outputs
        row["(largest change the bad weights made to a pasted output)"] = rig.shift
        moved = row["(update moves the logits by)"]
        row["(worst difference, as a share of the update's move)"] = worst / moved
        row["(smallest wrong-mask difference, as a share of the update's move)"] = min(row[k] for k in wrong) / moved
        if bar is not None:
            ok = ok and worst / moved < bar and min(row[k] for k in wrong) / moved >= 100 * bar and moved > 0.05 \
                and row["(adapter restored exactly after every mask)"] == 0.0
        del rig, pm, merged, clean
    res["passed"] = ok
    out.mkdir(parents=True, exist_ok=True)
    (out / ("check_tiny.json" if tiny else "check.json")).write_text(json.dumps(res, indent=1))
    print("check", "PASSED" if ok else "FAILED", flush=True)
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("out", type=Path); p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("info"); p.add_argument("out", type=Path)
    p = sub.add_parser("gate"); p.add_argument("authors", type=Path); p.add_argument("out", type=Path)
    p = sub.add_parser("run"); p.add_argument("authors", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, required=True); p.add_argument("--of", type=int, required=True)
    p.add_argument("--only", default=None, help="one condition by name, whatever the shard")
    p.add_argument("--check-first", action="store_true",
                   help="run the mask check before the 7B model and stop if it fails (for a launcher that runs one command)")
    a = ap.parse_args()
    a.out = Path(os.path.expandvars(str(a.out))).expanduser()      # a launcher may name the folder by an environment variable
    if a.cmd == "check":
        raise SystemExit(check(a.out, a.tiny))
    a.out.mkdir(parents=True, exist_ok=True)
    if getattr(a, "check_first", False) and check(a.out, False) != 0:
        raise SystemExit(1)
    if a.cmd == "info":
        info(a.out)
    elif a.cmd == "gate":
        gate(a.authors, a.out)
    else:
        run(a.authors, a.out, a.shard, a.of, a.only)


if __name__ == "__main__":
    main()
