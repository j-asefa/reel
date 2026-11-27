"""The read-only dashboard: no input controls, numbers match the record, offline,
and (served live) it follows a run as run.json changes."""
import json
import re
import threading
from http.server import ThreadingHTTPServer

import pytest
import torch

pw = pytest.importorskip("playwright.sync_api")

from circuitreel import DirectReadout, Recorder, write_dashboard  # noqa: E402
from circuitreel.serve import make_handler  # noqa: E402
from tiny_model import Tiny  # noqa: E402

PROMPTS, TARGETS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 6, 2, 3]], [5, 8]


def tiny_run(steps=9, live_path=None, direct=True):
    torch.manual_seed(0)
    model = Tiny()
    readout = DirectReadout({i: a.o for i, a in enumerate(model.attn)}, model.ln, model.emb) if direct else None
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    rec = Recorder(model, PROMPTS, TARGETS, every=3, vocab=[f"t{i}" for i in range(12)],
                   run_info={"name": "dash-test", "seed": 0, "chance": {"uniform_label": 0.1, "copy_random_context_label": 0.4}},
                   eval_fn=lambda m: {"heldout_accuracy": 0.25}, live_path=live_path, live_every_s=0.0, total_steps=steps,
                   answer_group_k=2, direct=readout)
    g = torch.Generator().manual_seed(1)
    for s in range(1, steps + 1):
        x = torch.randint(0, 12, (8, 6), generator=g)
        loss = torch.nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        rec.after_step(s, loss=loss)
    return rec


def fmt(x):
    return f"{x:.3f}" if x >= 0.001 or x == 0 else re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{x:.1e}")


def open_page(p, url, requests, errors):
    page = p.chromium.launch().new_page(viewport={"width": 1300, "height": 1000})
    page.on("request", lambda r: requests.append(r.url))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.goto(url)
    page.wait_for_selector("[data-testid=kpi-step]")
    return page


def test_static_dashboard(tmp_path):
    run = tiny_run().to_dict(state="finished")
    html = write_dashboard(run, tmp_path / "dashboard.html")
    requests, errors = [], []
    last = run["steps"][-1]
    obs = {(o["step"], o["prompt"]): o for o in run["observations"]}
    with pw.sync_playwright() as p:
        page = open_page(p, html.as_uri(), requests, errors)
        assert page.locator("input, select, textarea, button, [contenteditable]").count() == 0
        assert page.inner_text("[data-testid=status]") == "finished"
        assert page.inner_text("[data-testid=progress]").startswith(f"step {last} of 9")
        for pr in run["prompts"]:
            assert page.inner_text(f"[data-testid=p-{pr['id']}]") == fmt(obs[(last, pr["id"])]["baseline"]["p_target"])
        correct = sum(obs[(last, pr["id"])]["baseline"]["top_id"] == pr["target_id"] for pr in run["prompts"])
        assert f"{correct} / 2" in page.inner_text("[data-testid=kpi-correct]")
        assert "25.0%" in page.inner_text("[data-testid=kpi-acc]")
        # heatmaps: one cell per head per recorded step, and each importance cell equals the record
        for kind in ("mean", "zero"):
            assert page.locator(f"#importance-{kind} rect[data-head]").count() == len(run["steps"]) * 4
            d = sum(obs[(last, pr["id"])]["effects"][f"{kind}/L1H0"]["margin"] - obs[(last, pr["id"])]["baseline"]["margin"]
                    for pr in run["prompts"]) / 2       # the dashboard measures effects in logit margin
            page.locator(f"#importance-{kind} rect[data-head=L1H0][data-step='{last}']").hover()
            shown = re.search(r"= ([+−]\d+\.\d{3})", page.inner_text("#tooltip")).group(1).replace("−", "-")
            assert float(shown) == pytest.approx(d, abs=6e-4), kind
        # the numerical floor is stated wherever null references were recorded
        assert "untouched copy" in page.inner_text("#importance-mean-legend [data-testid=floor-note]")
        # direct effect and the gap: cells equal the record (direct Δ = −contribution; gap = measured − direct)
        direct = -sum(obs[(last, pr["id"])]["direct"]["L1H0"]["mean"] for pr in run["prompts"]) / 2
        measured = sum(obs[(last, pr["id"])]["effects"]["mean/L1H0"]["margin"] - obs[(last, pr["id"])]["baseline"]["margin"]
                       for pr in run["prompts"]) / 2
        for box, want in (("direct", direct), ("gap", measured - direct)):
            assert page.locator(f"#{box} rect[data-head]").count() == len(run["steps"]) * 4
            page.locator(f"#{box} rect[data-head=L1H0][data-step='{last}']").hover()
            shown = re.search(r"= ([+−]\d+\.\d{3})", page.inner_text("#tooltip")).group(1).replace("−", "-")
            assert float(shown) == pytest.approx(want, abs=6e-4), box
        # attention logit and entropy: cells equal the record (max over prompts; mean over prompts)
        want_logit = max(obs[(last, pr["id"])]["attention"]["L1H0"]["max_logit"] for pr in run["prompts"])
        want_ent = sum(obs[(last, pr["id"])]["attention"]["L1H0"]["entropy"] for pr in run["prompts"]) / 2
        for box, want, places in (("max-logit", want_logit, 2), ("entropy", want_ent, 3)):
            assert page.locator(f"#{box} rect[data-head]").count() == len(run["steps"]) * 4
            page.locator(f"#{box} rect[data-head=L1H0][data-step='{last}']").hover()
            shown = re.search(r": (-?\d+\.\d+)", page.inner_text("#tooltip")).group(1)
            assert float(shown) == pytest.approx(want, abs=0.6 * 10 ** -places), box
        # whole-layer heatmap: one row per layer; the shared-work panel draws all three series
        assert page.locator("#layers rect[data-head]").count() == len(run["steps"]) * 2
        for series in ("top", "sum", "random"):
            assert page.locator(f"#groups path[data-series={series}]").count() == 1, series
    assert errors == []
    assert all(u.startswith("file://") for u in requests)


def test_direct_panels_are_hidden_when_not_recorded(tmp_path):
    run = tiny_run(steps=3, direct=False).to_dict(state="finished")
    html = write_dashboard(run, tmp_path / "dashboard.html")
    requests, errors = [], []
    with pw.sync_playwright() as p:
        page = open_page(p, html.as_uri(), requests, errors)
        assert not page.locator("#direct-row").is_visible()
        assert page.locator("#attn-stats-row").is_visible()
        assert page.locator("#importance-mean rect[data-head]").count() == len(run["steps"]) * 4
    assert errors == []


def wait_text(page, sel, ok, timeout=10.0):
    import time
    end = time.time() + timeout
    while time.time() < end:
        if ok(page.inner_text(sel)):
            return
        page.wait_for_timeout(200)
    raise AssertionError(f"{sel} never satisfied; last text {page.inner_text(sel)!r}")


def test_live_dashboard_follows_training(tmp_path):
    live = tmp_path / "run.json"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    requests, errors = [], []
    try:
        torch.manual_seed(0)
        rec = Recorder(Tiny(), PROMPTS, TARGETS, every=1, live_path=live, live_every_s=0.0, total_steps=4)
        with pw.sync_playwright() as p:
            page = open_page(p, url, requests, errors)
            assert page.inner_text("[data-testid=status]") == "training"
            assert page.inner_text("[data-testid=progress]").startswith("step 0 of 4")
            rec.after_step(1); rec.after_step(2)
            wait_text(page, "[data-testid=progress]", lambda t: t.startswith("step 2 of 4"))
            rec.after_step(3); rec.after_step(4)
            rec.export(live)
            wait_text(page, "[data-testid=status]", lambda t: t == "finished")
            assert page.inner_text("[data-testid=progress]").startswith("step 4 of 4")
            assert page.locator("#answers-panel").is_visible()
            assert page.locator("#answers-groups tbody tr").count() == len(rec.to_dict()["steps"])
            assert page.locator("input, select, textarea, button").count() == 0
            # verdicts follow the record: the page fetched stats.json and states the rule
            assert "excludes 0" in page.inner_text("#importance-zero-legend [data-testid=verdict-note]")
    finally:
        server.shutdown()
    assert errors == []
    assert all(u.startswith(url) for u in requests), requests
    assert any(u.endswith("/stats.json") for u in requests), requests


def test_attention_stats_panels_are_hidden_for_records_without_them(tmp_path):
    run = tiny_run(steps=3, direct=False).to_dict(state="finished")
    for o in run["observations"]:
        for att in o["attention"].values():
            att.pop("max_logit"); att.pop("entropy")
    html = write_dashboard(run, tmp_path / "dashboard.html")
    requests, errors = [], []
    with pw.sync_playwright() as p:
        page = open_page(p, html.as_uri(), requests, errors)
        assert not page.locator("#attn-stats-row").is_visible()
        assert page.locator("#importance-mean rect[data-head]").count() == len(run["steps"]) * 4
    assert errors == []
