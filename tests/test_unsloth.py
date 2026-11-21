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
