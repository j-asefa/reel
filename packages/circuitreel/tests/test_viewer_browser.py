"""Open a generated replay in headless Chromium (file://), drive it, and compare
the displayed numbers with the underlying record. Set CIRCUITREEL_REPLAY=path.html
to check a specific replay (e.g. the delivered demo); otherwise a tiny run is generated."""
import json
import os
import re
from pathlib import Path

import pytest
import torch

pw = pytest.importorskip("playwright.sync_api")

from circuitreel import Recorder, write_html  # noqa: E402
from tiny_model import Tiny  # noqa: E402


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    env = os.environ.get("CIRCUITREEL_REPLAY")
    if env:
        html = Path(env).resolve()
    else:
        torch.manual_seed(0)
        model = Tiny()
        opt = torch.optim.Adam(model.parameters(), 1e-2)
        rec = Recorder(model, [[1, 5, 2, 7, 1], [3, 8, 4, 9, 6, 2, 3]], [5, 8], every=3,
                       vocab=[f"t{i}" for i in range(12)], run_info={"name": "browser-test", "seed": 0})
        for s in range(1, 10):
            x = torch.randint(0, 12, (8, 6))
            loss = torch.nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
            opt.zero_grad(); loss.backward(); opt.step()
            rec.after_step(s, loss=loss)
        html = tmp_path_factory.mktemp("replay") / "replay.html"
        write_html(rec.to_dict(), html)
    blob = re.search(r'<script type="application/json" id="run-data">(.*?)</script>', html.read_text(), re.S).group(1)
    return html, json.loads(blob)


def fmt(x):
    # mirrors the viewer's JS formatting (toFixed(3) / toExponential(1))
    return f"{x:.3f}" if x >= 0.001 or x == 0 else re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{x:.1e}")


def fmt_metric(x, metric):
    if x is None:
        return "not recorded"
    return fmt(x) if metric == "p" else (f"{x:.3f}" if metric == "logprob" else f"{x:.2f}")


def expected(o, hid, metric, kind):
    import math
    b = o["baseline"]["p_target"] if metric == "p" else o["baseline"].get(metric)
    e = (o.get("effects") or {}).get(f"{kind}/{hid}")
    a = None if not e else (math.exp(e["logprob"]) if metric == "p" and e.get("logprob") is not None else e.get(metric))
    return fmt_metric(b, metric), fmt_metric(a, metric)


def test_replay_in_browser(replay):
    html, run = replay
    obs = {(o["step"], o["prompt"]): o for o in run["observations"]}
    requests, errors = [], []
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on("request", lambda r: requests.append(r.url))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(html.as_uri())
        page.wait_for_selector("[data-testid=p-baseline]")
        steps = run["steps"]

        def check(step, pid, hid, ablate):
            o = obs[(step, pid)]
            assert page.inner_text("[data-testid=step-label]").startswith(f"step {step:,} ·")
            st = page.evaluate("window.__circuitreel.state")
            want_b, want_a = expected(o, hid, st["metric"], st["kind"])
            assert page.inner_text("[data-testid=p-baseline]") == want_b, st
            assert page.inner_text("[data-testid=p-ablated]") == want_a, st
            w = o["attention"][hid]["weights"]
            shown = [page.inner_text(f"[data-testid=attn-w-{i}]") for i in range(len(w))]
            assert shown == [f"{x:.3f}" for x in w]
            assert page.locator(".tokcol").count() == len(w)       # pinned grid row = selected head
            assert page.locator("#attn-grid tr.pinned").get_attribute("data-hid") == hid
            assert page.inner_text("[data-testid=step-chip]") == f"step {step:,}"
            n_paths = page.locator("#timeline path[data-series]").count()
            assert n_paths == (2 if ablate else 1)
            st = page.evaluate("window.__circuitreel.state")
            assert (steps[st["si"]], st["pid"], st["hid"], st["ablate"]) == (step, pid, hid, ablate)

        last = run["prompts"][-1]["id"]
        h_last = run["probe"]["heads"][-1]["id"]
        check(steps[-1], "p0", run["probe"]["heads"][0]["id"], False)
        # scrub to the first step with the slider
        page.locator("[data-testid=step-slider]").fill("0")
        check(steps[0], "p0", run["probe"]["heads"][0]["id"], False)
        # switch prompt and head; step must stay synchronised
        page.select_option("[data-testid=prompt-select]", last)
        page.click(f"[data-testid=head-{h_last}]")
        check(steps[0], last, h_last, False)
        # toggle ablation overlay
        page.click("[data-testid=ablate-toggle]")
        assert page.get_attribute("[data-testid=ablate-toggle]", "aria-pressed") == "true"
        check(steps[0], last, h_last, True)
        # step buttons and keyboard snap to observed steps
        page.click("#next")
        check(steps[1], last, h_last, True)
        page.locator("body").press("ArrowRight")
        check(steps[min(2, len(steps) - 1)], last, h_last, True)
        # clicking in the timeline snaps to the nearest observed step
        if page.evaluate("window.__circuitreel.state.log"):
            page.click("#log-toggle")                       # linear axis for an easy expected value
        hit = page.locator("#timeline svg rect[fill=transparent]")
        box = hit.bounding_box()
        frac = 0.8
        hit.click(position={"x": box["width"] * frac, "y": box["height"] / 2})
        target = steps[0] + frac * (max(steps[-1], steps[0] + 1) - steps[0])
        expect = min(steps, key=lambda s: abs(s - target))
        check(expect, last, h_last, True)
        page.locator("[data-testid=step-slider]").fill(str(len(steps) - 1))
        check(steps[-1], last, h_last, True)
        # ablated curve vertices equal the recorded values for that head
        d = page.get_attribute("#timeline path[data-series=ablated]", "d")
        st = page.evaluate("window.__circuitreel.state")
        recorded = [s for s in steps
                    if ((obs[(s, last)].get("effects") or {}).get(f"{st['kind']}/{h_last}") or {}).get(st["metric"] if st["metric"] != "p" else "logprob") is not None]
        assert len(re.findall(r"[ML]", d)) == len(recorded)
        # both axis scales keep the curve vertices aligned with the record
        page.click("#log-toggle")
        check(steps[-1], last, h_last, True)
        # a "recorded moment" card jumps to a consistent state
        page.locator("#moments .card").nth(1).click()
        st = page.evaluate("window.__circuitreel.state")
        check(steps[st["si"]], st["pid"], st["hid"], st["ablate"])
        page.locator("#moments .card").last.click()
        check(steps[-1], last, page.evaluate("window.__circuitreel.state.hid"), True)
        h_last = page.evaluate("window.__circuitreel.state.hid")
        # metric and ablation-kind switches read the matching recorded values
        kinds = list(run.get("interventions", {}).get("kinds", {"zero": 1}))
        for metric in ("p", "margin", "logprob"):
            page.click(f"[data-testid=metric-{metric}]")
            for kind in kinds:
                page.click(f"[data-testid=kind-{kind}]")
                check(steps[-1], last, h_last, True)
        # state survives reload via URL hash
        page.reload()
        page.wait_for_selector("[data-testid=p-baseline]")
        check(steps[-1], last, h_last, True)
        if os.environ.get("CIRCUITREEL_SCREENSHOT"):
            page.set_viewport_size({"width": 1240, "height": 1100})
            page.screenshot(path=os.environ["CIRCUITREEL_SCREENSHOT"], full_page=True)
        browser.close()
    assert errors == []
    assert all(u.startswith("file://") for u in requests), [u for u in requests if not u.startswith("file://")]
