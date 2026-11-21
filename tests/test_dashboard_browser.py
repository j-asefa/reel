"""The read-only dashboard: no input controls, numbers match the record, offline,
and (served live) it follows a run as run.json changes."""
import json
import re
import threading
from http.server import ThreadingHTTPServer

import pytest
import torch

pw = pytest.importorskip("playwright.sync_api")

from circuitreel import Recorder, write_dashboard  # noqa: E402
from circuitreel.serve import make_handler  # noqa: E402
from tiny_model import Tiny  # noqa: E402

PROMPTS, TARGETS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 6, 2, 3]], [5, 8]


def tiny_run(steps=9, live_path=None):
    torch.manual_seed(0)
    model = Tiny()
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    rec = Recorder(model, PROMPTS, TARGETS, every=3, vocab=[f"t{i}" for i in range(12)],
                   run_info={"name": "dash-test", "seed": 0, "chance": {"uniform_label": 0.1, "copy_random_context_label": 0.4}},
                   eval_fn=lambda m: {"heldout_accuracy": 0.25}, live_path=live_path, live_every_s=0.0, total_steps=steps)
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
        # heatmaps: one cell per head per recorded step, and the importance cell equals the record
        assert page.locator("#importance rect[data-head]").count() == len(run["steps"]) * 4
        d = sum(obs[(last, pr["id"])]["ablated"]["L1H0"] - obs[(last, pr["id"])]["baseline"]["p_target"] for pr in run["prompts"]) / 2
        cell = page.locator(f"#importance rect[data-head=L1H0][data-step='{last}']")
        cell.hover()
        assert re.sub("−", "-", page.inner_text("#tooltip")).endswith(f"{d:+.3f}")
    assert errors == []
    assert all(u.startswith("file://") for u in requests)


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
            assert page.locator("input, select, textarea, button").count() == 0
    finally:
        server.shutdown()
    assert errors == []
    assert all(u.startswith(url) for u in requests), requests
