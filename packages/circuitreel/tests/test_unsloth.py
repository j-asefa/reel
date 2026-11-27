"""Unsloth adapter (apply_o wrapper) on a CPU stand-in for Unsloth's fast attention.

The stand-in reproduces the contract the adapter relies on (unsloth 2026.11.9 qwen3.py):
the attention module holds ``apply_o`` as an instance attribute, a plain function called
``fn(module, X)`` on the merged heads, and an inference path that calls ``o_proj``
directly. Real-Unsloth evidence is the GPU run recorded in docs/unsloth-spike-plan.md.
"""
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from circuitreel import Recorder
from circuitreel.format import validate_run
from circuitreel.integrations.unsloth import GuardError, attach

V, D, H, DH, L = 13, 16, 4, 4, 2


def original_apply_o(self, X):
    return self.o_proj(X)


class FastAttention(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer_idx, self.head_dim = layer, DH
        self.config = SimpleNamespace(num_attention_heads=H)
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(D, H * DH, bias=False) for _ in range(3))
        self.o_proj = nn.Linear(H * DH, D, bias=False)
        self.apply_o = original_apply_o          # Unsloth sets this per instance
        self.inference_path = False

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (p(x).view(B, T, H, DH).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        A = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, H * DH)
        if self.inference_path:                  # like Qwen3Attention_fast_forward_inference
            return self.o_proj(A)
        return getattr(self, "apply_o", original_apply_o)(self, A)


class Out(SimpleNamespace):
    pass


class FastModel(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, D)
        self.layers = nn.ModuleList(FastAttention(i) for i in range(L))
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, input_ids, use_cache=False):
        x = self.emb(input_ids)
        for a in self.layers:
            x = x + a(x)
        return Out(logits=self.head(x))


PROMPTS = [[1, 2, 3, 1], [4, 5, 6, 4], [7, 8, 9]]
TARGETS = [2, 5, 8]


def ids():
    return torch.tensor([PROMPTS[0], PROMPTS[1]])


def test_unprobed_forward_is_untouched():
    model = FastModel().eval()
    before = model(ids()).logits
    ad = attach(model)
    assert set(ad.wrapped.values()) == {"original_apply_o"}
    assert torch.equal(model(ids()).logits, before)
    ad.detach()
    assert all(m.apply_o is original_apply_o for m in model.layers)


def test_zero_ablation_matches_o_proj_prehook():
    from circuitreel.tap import _ProbeState
    model = FastModel().eval()
    ad = attach(model)
    for layer, head in [(0, 1), (1, 3)]:
        for l, tap in ad.taps.items():
            keep = torch.ones(2, H)
            if l == layer:
                keep[:, head] = 0
            tap._probe = _ProbeState(ablate_keep=keep)
        with torch.no_grad():
            got = ad.forward_fn(model, ids())
        for tap in ad.taps.values():
            tap._probe = None

        def pre(mod, args, head=head):
            x = args[0].clone()
            x[..., head * DH:(head + 1) * DH] = 0
            return (x,)
        h = model.layers[layer].o_proj.register_forward_pre_hook(pre)
        with torch.no_grad():
            want = model(ids()).logits
        h.remove()
        assert torch.allclose(got, want, atol=1e-6)


def test_recorder_without_attention_rows_validates_and_renders(tmp_path):
    model = FastModel()
    ad = attach(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = Recorder(model, PROMPTS, TARGETS, probes=2, total_steps=4, taps=ad.taps,
                   forward_fn=ad.forward_fn, capture_attention=False, vocab=[f"t{i}" for i in range(V)])
    assert rec.every == 2 and rec.answer_group_k == 0
    for step in range(1, 5):
        x = torch.randint(0, V, (4, 6))
        loss = F.cross_entropy(model(x[:, :-1]).logits.reshape(-1, V), x[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
        rec.after_step(step, loss)
    run = rec.export(tmp_path / "r.json", dashboard=str(tmp_path / "d.html"), html=str(tmp_path / "r.html"))
    validate_run(run)
    assert run["steps"] == [0, 2, 4]
    assert run["probe"]["attention_method"] == "not_recorded"
    assert all("attention" not in o for o in run["observations"])
    assert {"zero/L0H0", "mean/L1H3", "zero/layer_L1"} <= set(run["observations"][0]["effects"])
    cost = run["probe"]["cost"]
    assert cost["probes"] == 3 and cost["probe_s"] > 0 and cost["train_s"] > 0
    assert rec.summary(4)["delta_logprob/zero/L0H0"] is not None


def test_guard_replaced_apply_o_raises():
    model = FastModel()
    ad = attach(model)
    model.layers[1].apply_o = original_apply_o       # Unsloth reassigning it after attach
    with pytest.raises(GuardError, match="layer 1: apply_o was replaced"):
        Recorder(model, PROMPTS, TARGETS, every=1, taps=ad.taps, forward_fn=ad.forward_fn,
                 capture_attention=False)


def test_guard_inference_path_bypass_raises():
    model = FastModel()
    ad = attach(model)
    model.layers[0].inference_path = True            # o_proj called directly, apply_o skipped
    with pytest.raises(GuardError, match=r"\{0: 0\}"):
        Recorder(model, PROMPTS, TARGETS, every=1, taps=ad.taps, forward_fn=ad.forward_fn,
                 capture_attention=False)


def test_attach_needs_apply_o():
    model = FastModel()
    for m in model.layers:
        del m.apply_o
    with pytest.raises(GuardError, match="get_peft_model"):
        attach(model)


def test_schedule_and_budget_warning():
    model = FastModel()
    ad = attach(model)
    with pytest.raises(ValueError, match="exactly one"):
        Recorder(model, PROMPTS, TARGETS, taps=ad.taps, forward_fn=ad.forward_fn, capture_attention=False)
    with pytest.raises(ValueError, match="total_steps"):
        Recorder(model, PROMPTS, TARGETS, probes=3, taps=ad.taps, forward_fn=ad.forward_fn, capture_attention=False)
    rec = Recorder(model, PROMPTS, TARGETS, probes=3, total_steps=10, taps=ad.taps,
                   forward_fn=ad.forward_fn, capture_attention=False, cost_budget=1e-9)
    assert rec.every == 4
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for s in range(1, 11):
            rec.after_step(s)
    msgs = [str(x.message) for x in w if "probing is costing" in str(x.message)]
    assert len(msgs) == 1 and "probes=" in msgs[0]
    assert rec.to_dict()["probe"]["planned_probes"] == 3


def test_dashboard_and_replay_load_without_attention_rows(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    model = FastModel()
    ad = attach(model)
    rec = Recorder(model, PROMPTS, TARGETS, every=1, taps=ad.taps, forward_fn=ad.forward_fn,
                   capture_attention=False, vocab=[f"t{i}" for i in range(V)], cost_budget=None)
    rec.after_step(1)
    rec.export(tmp_path / "r.json", dashboard=str(tmp_path / "d.html"), html=str(tmp_path / "r.html"))
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for name in ("d.html", "r.html"):
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                page.goto((tmp_path / name).as_uri())
                page.wait_for_timeout(300)
                assert errors == [], (name, errors)
                assert "L1H3" in page.content()
        finally:
            browser.close()


def test_focus_probes_cover_top_heads_and_full_bookends(tmp_path):
    model = FastModel()
    ad = attach(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = ad.recorder(PROMPTS, TARGETS, total_steps=7, probes=3, focus_k=2, cost_budget=None,
                      vocab=[f"t{i}" for i in range(V)])
    assert rec.every == 3
    for step in range(1, 8):
        x = torch.randint(0, V, (4, 6))
        loss = F.cross_entropy(model(x[:, :-1]).logits.reshape(-1, V), x[:, 1:].reshape(-1))
        loss.backward(); opt.step(); opt.zero_grad()
        rec.after_step(step, loss)
    run = rec.export(tmp_path / "r.json", dashboard=str(tmp_path / "d.html"))
    validate_run(run)
    assert run["steps"] == [0, 3, 6, 7]                      # 7 = total_steps, a full probe
    focus = {f["step"]: f for f in run["probe"]["focus"]["steps"]}
    assert [focus[s]["full"] for s in (0, 3, 6, 7)] == [True, False, False, True]
    assert focus[3]["ranked_at"] == 0 and len(focus[3]["heads"]) == 2
    heads = [f"L{l}H{h}" for l in range(L) for h in range(H)]
    by = {(o["step"], o["prompt"]): o for o in run["observations"]}
    for s in (0, 7):
        assert all(f"zero/{h}" in by[(s, "p0")]["effects"] for h in heads)
    eff3 = by[(3, "p0")]["effects"]
    assert {h for h in heads if f"zero/{h}" in eff3} == set(focus[3]["heads"])
    assert "zero/layer_L0" in eff3 and "mean/layer_L1" in eff3
    # the cheap probe's top heads are the ones with the largest |zero effect| at step 0
    base = {p: by[(0, p)]["baseline"]["logprob"] for p in ("p0", "p1", "p2")}
    score = {h: sum(abs(by[(0, p)]["effects"][f"zero/{h}"]["logprob"] - base[p]) for p in base) for h in heads}
    assert set(focus[3]["heads"]) == set(sorted(heads, key=lambda h: -score[h])[:2])


def test_focus_dashboard_renders_missing_effects(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    model = FastModel()
    ad = attach(model)
    rec = ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, focus_k=1, cost_budget=None,
                      vocab=[f"t{i}" for i in range(V)])
    for s in range(1, 5):
        rec.after_step(s)
    rec.export(tmp_path / "r.json", dashboard=str(tmp_path / "d.html"), html=str(tmp_path / "r.html"))
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for name in ("d.html", "r.html"):
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                page.goto((tmp_path / name).as_uri())
                page.wait_for_timeout(300)
                assert errors == [], (name, errors)
        finally:
            browser.close()


# ---------------------------------------------------------------- direct logit attribution
class Block(nn.Module):
    """A decoder layer that owns its attention, as in Unsloth's Llama-family models."""
    def __init__(self, layer):
        super().__init__()
        self.self_attn = FastAttention(layer)

    def forward(self, x):
        return (x + self.self_attn(x),)             # a tuple, like the real layer outputs


class ReadoutModel(nn.Module):
    """Stand-in with decoder layers, a final RMSNorm and an ``lm_head``. Like Unsloth, the final
    norm is applied by a kernel that reads the norm module's weight; the module is never called."""
    def __init__(self, cap=False):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Block(i) for i in range(L))
        self.norm = nn.RMSNorm(D, eps=1e-6)
        with torch.no_grad():
            self.norm.weight.uniform_(0.5, 1.5)
        self.lm_head = nn.Linear(D, V, bias=False)
        self.cap = cap

    @property
    def layers(self):
        return [b.self_attn for b in self.blocks]

    def forward(self, input_ids, use_cache=False):
        x = self.emb(input_ids)
        for blk in self.blocks:
            x = blk(x)[0]
        x = F.rms_norm(x, (D,), self.norm.weight, 1e-6)          # not self.norm(x): no hook fires
        logits = self.lm_head(x)
        return Out(logits=15 * torch.tanh(logits / 15) if self.cap else logits)


def lora_apply_o(self, X):                         # like Unsloth's fused apply_lora_o: o_proj plus a low-rank delta
    return self.o_proj(X) + (X @ self.lora_A.T) @ self.lora_B.T


def test_direct_attribution_uses_the_wrapped_apply_o_and_matches_reference():
    model = ReadoutModel().eval()
    g = torch.Generator().manual_seed(5)
    for m in model.layers:
        m.lora_A, m.lora_B = torch.randn(2, H * DH, generator=g) * 0.3, torch.randn(D, 2, generator=g) * 0.3
        m.apply_o = lora_apply_o
    ad = attach(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # "auto" must succeed here, without the fallback warning
        rec = ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None)
    run = rec.to_dict()
    validate_run(run)
    assert run["probe"]["direct"]["norm"].startswith("rmsnorm")
    # reference for one head: effective projection (o_proj + B A) columns, frozen RMSNorm, lm_head rows
    p, t, l, h = PROMPTS[0], TARGETS[0], 1, 2
    seen = {}
    a = model.layers[l]
    h1 = a.o_proj.register_forward_pre_hook(lambda mod, args: seen.__setitem__("z", args[0].detach()))
    h2 = model.blocks[-1].register_forward_hook(lambda mod, args, out: seen.__setitem__("x", out[0].detach()))
    with torch.no_grad():
        logits = model(torch.tensor([p])).logits[0, -1]
    h1.remove(); h2.remove()
    others = logits.clone(); others[t] = float("-inf")
    d = model.lm_head.weight[t] - model.lm_head.weight[int(others.argmax())]
    sl = slice(h * DH, (h + 1) * DH)
    W = a.o_proj.weight + a.lora_B @ a.lora_A
    c = W[:, sl] @ seen["z"][0, -1, sl]
    x = seen["x"][0, -1]
    want = float(((c / (x.pow(2).mean() + 1e-6).sqrt() * model.norm.weight) @ d).detach())
    got = next(o for o in run["observations"] if o["step"] == 0 and o["prompt"] == "p0")["direct"][f"L{l}H{h}"]["zero"]
    assert got == pytest.approx(want, abs=2e-5)
    rec.after_step(2); rec.after_step(4)           # later probes: the guard still sees one wrapper call per layer
    assert all("direct" in o for per in rec.observations.values() for o in per)
    # a hook on the norm module alone would never fire on this model: that is refused, not misrecorded
    from circuitreel import DirectReadout, DirectReadoutError
    hooked_norm = DirectReadout(ad.direct().out_proj, model.norm, model.lm_head)
    with pytest.raises(DirectReadoutError, match="resid_from"):
        ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None, direct=hooked_norm)
    ad.detach()


def test_direct_auto_falls_back_with_a_warning_and_can_be_required_or_switched_off():
    capped = ReadoutModel(cap=True).eval()         # soft-capped logits: the readout check must refuse
    ad = attach(capped)
    with pytest.warns(RuntimeWarning, match="without direct logit attribution"):
        rec = ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None)
    assert "direct" not in rec.to_dict()["probe"] and all("direct" not in o for o in rec.observations[0])
    from circuitreel import DirectReadoutError
    with pytest.raises(DirectReadoutError):         # required: the failed check raises
        ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None, direct=ad.direct())
    ad.detach()
    plain = FastModel().eval()                      # no final norm to find: falls back too
    ad = attach(plain)
    with pytest.warns(RuntimeWarning, match="candidate final norms"):
        ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rec = ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None, direct=None)
    assert "direct" not in rec.to_dict()["probe"]
    ad.detach()


# ---------------------------------------------------------------- snapshots: probe off the training process
def _adapter_like():
    """ReadoutModel where only the output projections train, like a LoRA on o_proj."""
    m = ReadoutModel()                              # seeds itself
    for n, p in m.named_parameters():
        p.requires_grad_("o_proj" in n)
    return m


def _fit(model, hook, steps=8):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    g = torch.Generator().manual_seed(3)
    for s in range(1, steps + 1):
        x = torch.randint(0, V, (6, 5), generator=g)
        loss = F.cross_entropy(model(x[:, :-1]).logits.flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        hook(s, loss)


def test_probe_spool_reproduces_in_loop_recording(tmp_path):
    pytest.importorskip("safetensors")
    import json
    from circuitreel.integrations.unsloth import snapshot_writer
    from circuitreel.snapshots import SpoolError, read_spool
    steps = 8
    # in the loop
    m1 = _adapter_like()
    ad1 = attach(m1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec1 = ad1.recorder(PROMPTS, TARGETS, total_steps=steps, probes=4, cost_budget=None)
    _fit(m1, rec1.after_step, steps)
    ad1.detach()
    # snapshots only: the training script never attaches the adapter
    m2 = _adapter_like()
    snap = snapshot_writer(m2, tmp_path / "spool", total_steps=steps, probes=4)
    _fit(m2, snap.after_step, steps)
    snap.close()
    for (n, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), n
    assert [r["step"] for r in read_spool(tmp_path / "spool")[1]] == [0, 2, 4, 6, 8]
    # a separately built copy probes the spool and writes the record and dashboard
    worker = _adapter_like()
    rec2 = attach(worker).probe_spool(tmp_path / "spool", PROMPTS, TARGETS, out_dir=tmp_path / "out")
    assert (tmp_path / "out" / "run.json").exists() and (tmp_path / "out" / "dashboard.html").exists()
    r1, r2 = rec1.to_dict(), json.loads((tmp_path / "out" / "run.json").read_text())
    validate_run(r2)
    key = lambda r: json.dumps({"steps": r["steps"], "observations": r["observations"], "train_loss": r["train_loss"],
                                "focus": r["probe"].get("focus"), "list": r["interventions"]["list"]}, sort_keys=True)
    assert key(r1) == key(r2)
    assert r2["run"]["snapshots"]["spool_state"] == "finished" and "direct" in r2["probe"]
    # a worker built differently is refused
    other = _adapter_like()
    with torch.no_grad():
        other.emb.weight.add_(0.01)                 # a different base model
    with pytest.raises(SpoolError, match="frozen weights"):
        attach(other).probe_spool(tmp_path / "spool", PROMPTS, TARGETS)


def test_snapshot_writer_default_schedule_matches_the_recorder_default(tmp_path):
    pytest.importorskip("safetensors")
    from circuitreel.integrations.unsloth import snapshot_writer
    m = _adapter_like()
    snap = snapshot_writer(m, tmp_path / "s", total_steps=45, background=False)
    took = [s for s in range(1, 46) if snap.after_step(s)]
    snap.close()
    ad = attach(_adapter_like())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = ad.recorder(PROMPTS, TARGETS, total_steps=45, cost_budget=None)
    assert took == [s for s in range(1, 46) if s % rec.every == 0 or s in rec.extra_steps] == [5, 10, 15, 20, 25, 30, 35, 40, 45]


# ---------------------------------------------------------------- MLP taps
class MLPBlock(Block):
    def __init__(self, layer):
        super().__init__(layer)
        self.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.inference_path = False

    def forward(self, x):
        x = x + self.self_attn(x)
        if self.inference_path:                       # like fast_swiglu_inference(self.mlp, x): no module call
            return (x + self.mlp[2](self.mlp[1](self.mlp[0](x))),)
        return (x + self.mlp(x),)


class MLPModel(ReadoutModel):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.blocks = nn.ModuleList(MLPBlock(i) for i in range(L))


def test_mlp_taps_match_a_hook_reference_and_guard_the_inference_path():
    model = MLPModel().eval()
    before = model(ids()).logits
    ad = attach(model, mlp=True)
    assert torch.equal(model(ids()).logits, before) and sorted(ad.mlp_taps) == [0, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = ad.recorder(PROMPTS, TARGETS, total_steps=4, probes=2, cost_budget=None, ablations=("zero",), direct=None)
    run = rec.to_dict()
    validate_run(run)
    for pi, (p, t) in enumerate(zip(PROMPTS, TARGETS)):
        for l in range(L):
            h = model.blocks[l].mlp.register_forward_hook(lambda mod, a, out: torch.zeros_like(out))
            with torch.no_grad():
                logits = model(torch.tensor([p])).logits[0, -1]
            h.remove()
            got = next(o for o in run["observations"] if o["step"] == 0 and o["prompt"] == f"p{pi}")["effects"][f"zero/mlp_L{l}"]
            assert got["logprob"] == pytest.approx(float(torch.log_softmax(logits, -1)[t]), rel=1e-5, abs=2e-5)
    # a multi-token probe set switches direct attribution off instead of failing
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rec2 = ad.recorder([[1, 2, 3, 1]], [[2, 3]], total_steps=4, probes=2, cost_budget=None, ablations=("zero",))
    assert "direct" not in rec2.to_dict()["probe"] and rec2.to_dict()["prompts"][0]["target_ids"] == [2, 3]
    # a forward that skips the MLP module is refused
    model.blocks[1].inference_path = True
    with pytest.raises(GuardError, match="MLP tap calls"):
        rec.probe(2)
    model.blocks[1].inference_path = False
    ad.detach()
    assert not any(hasattr(m, "circuitreel_mlp_tap") for m in model.modules())
    assert torch.equal(model(ids()).logits, before)
