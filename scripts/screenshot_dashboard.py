"""PNG screenshots of a circuitreel dashboard's panels (for docs and posts).

    python scripts/screenshot_dashboard.py replays/nanochat_recall_dashboard.html docs/img/nanochat \
        curves importance-mean groups answer-attn layers

Each id names a chart; the screenshot is of the panel (card) that contains it. Also writes
<prefix>_full.png. Needs Playwright with Chromium (pip install -e '.[test]').
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

html, prefix, *ids = sys.argv[1:]
prefix = Path(prefix)
prefix.parent.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    page.goto(Path(html).resolve().as_uri())
    page.wait_for_timeout(800)                       # charts render on load
    page.screenshot(path=f"{prefix}_full.png", full_page=True)
    for i in ids:
        panel = page.locator(f"#{i}").locator("xpath=ancestor::*[contains(@class,'panel')][1]")
        panel.screenshot(path=f"{prefix}_{i.replace('-', '_')}.png")
        print(f"{prefix}_{i.replace('-', '_')}.png")
    b.close()
