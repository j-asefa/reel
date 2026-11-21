"""The dashboard draws intervention cells by circuitreel.stats verdicts: exported pages embed
them, `circuitreel serve` serves them at /stats.json, and only `detected` cells are coloured."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

pw = pytest.importorskip("playwright.sync_api")

from circuitreel.export import render_dashboard  # noqa: E402
from circuitreel.serve import make_handler  # noqa: E402
from circuitreel.stats import dashboard_stats  # noqa: E402
from test_dashboard_browser import open_page, tiny_run  # noqa: E402


def embedded_stats(html: str) -> dict:
    start = html.index('id="stats-data">') + len('id="stats-data">')
    return json.loads(html[start:html.index("</script>", start)])


def test_exported_dashboard_embeds_the_verdicts():
    run = tiny_run().to_dict(state="finished")
    st = embedded_stats(render_dashboard(run))
    assert st == json.loads(json.dumps(dashboard_stats(run)))
    assert st["metric"] == "margin" and st["n_prompts"] == 2 and st["steps"] == run["steps"]
    for kind in ("mean", "zero"):
        ser = st["cells"][f"{kind}/L1H0"]
        assert len(ser) == len(run["steps"]) and all(c is None or c[0] in
                                                      ("within_noise", "uncertain", "small", "detected") for c in ser)


def test_only_detected_cells_are_coloured(tmp_path):
    run = tiny_run().to_dict(state="finished")
    st = dashboard_stats(run)
    last = len(run["steps"]) - 1
    # force known verdicts at the last step: L1H0 uncertain, L1H1 small, L0H0 detected
    for head, v in (("L1H0", "uncertain"), ("L1H1", "small"), ("L0H0", "detected")):
        st["cells"][f"zero/{head}"][last] = [v, -1.0, 1.0]
    page_path = tmp_path / "dashboard.html"
    page_path.write_text(render_dashboard(run, stats=st), encoding="utf-8")
    step = run["steps"][last]
    requests, errors = [], []
    with pw.sync_playwright() as p:
        page = open_page(p, page_path.as_uri(), requests, errors)
        fill = lambda h: page.locator(f"#importance-zero rect[data-head={h}][data-step='{step}']").get_attribute("fill")
        assert fill("L1H0") == fill("L1H1")                     # both neutral
        assert fill("L0H0") != fill("L1H0")                     # detected keeps its colour
        page.locator(f"#importance-zero rect[data-head=L1H0][data-step='{step}']").hover()
        assert "uncertain: the interval includes 0" in page.inner_text("#tooltip")
        assert "over 2 prompts" in page.inner_text("#tooltip")
        note = page.inner_text("#importance-zero-legend [data-testid=verdict-note]")
        assert "excludes 0" in note and "Fewer than 20 prompts" in note
        assert "untouched copy" in page.inner_text("#importance-zero-legend [data-testid=floor-note]")
    assert errors == []


def test_serve_returns_stats_and_recomputes_only_when_the_record_changes(tmp_path, monkeypatch):
    live = tmp_path / "run.json"
    rec = tiny_run(steps=3)
    live.write_text(json.dumps(rec.to_dict(state="running")), encoding="utf-8")
    calls = []
    import circuitreel.serve as serve_mod
    real = serve_mod.dashboard_stats
    monkeypatch.setattr(serve_mod, "dashboard_stats", lambda run: calls.append(1) or real(run))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        get = lambda path: urllib.request.urlopen(url + path).read()
        st = json.loads(get("/stats.json"))
        assert st["steps"] == json.loads(live.read_text())["steps"] and "zero/L1H0" in st["cells"]
        get("/stats.json"); get("/")
        assert len(calls) == 1                                  # cached while run.json is unchanged
        live.write_text(json.dumps(rec.to_dict(state="finished")) + " ", encoding="utf-8")
        get("/stats.json")
        assert len(calls) == 2
    finally:
        server.shutdown()


def test_replay_shows_the_effect_across_all_prompts(tmp_path):
    from circuitreel.export import render_html
    from circuitreel.stats import replay_stats
    run = tiny_run().to_dict(state="finished")
    st = replay_stats(run)
    assert set(st) == {"margin", "logprob"} and st["logprob"]["metric"] == "logprob"
    last = len(run["steps"]) - 1
    st["margin"]["cells"]["mean/L0H0"][last] = ["uncertain", -0.5, 0.25, -0.125]
    page_path = tmp_path / "replay.html"
    page_path.write_text(render_html(run, stats=st), encoding="utf-8")
    errors = []
    with pw.sync_playwright() as p:
        page = p.chromium.launch().new_page(viewport={"width": 1300, "height": 1000})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(page_path.as_uri() + "#hid=L0H0")
        page.wait_for_selector("[data-testid=comparison]")
        page.locator("[data-testid=head-L0H0]").click()
        page.locator("[data-testid=kind-mean]").click()
        text = page.inner_text("[data-testid=across-prompts]")
        assert "This prompt only" in text and "across all 2 prompts" in text
        assert "uncertain (the interval includes 0)" in text and "[−0.500, +0.250]" in text and "provisional" in text
        page.locator("[data-testid=metric-p]").click()        # P has no verdict
        assert "not P" in page.inner_text("[data-testid=across-prompts]")
    assert errors == []
