"""``circuitreel serve``: a tiny read-only HTTP server for watching a run live.

Serves the dashboard at ``/`` (re-reading ``run.json`` on each request), the raw
record at ``/run.json`` and the interactive replay at ``/replay``. Standard library only.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .export import render_dashboard, render_html

WAITING = """<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="2">
<title>circuitreel · waiting</title><body style="font:15px system-ui;padding:40px;color:#6b6e78">
Waiting for <code>{path}</code>: start training with a live recorder; this page refreshes itself.</body>"""


def make_handler(run_json: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/replay", "/run.json"):
                if not run_json.exists():
                    if path == "/run.json":
                        return self._send(404, b"{}", "application/json")
                    return self._send(200, WAITING.format(path=run_json).encode(), "text/html; charset=utf-8")
                raw = run_json.read_bytes()
                if path == "/run.json":
                    return self._send(200, raw, "application/json")
                run = json.loads(raw)
                html = render_html(run) if path == "/replay" else render_dashboard(run, live=True)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            self._send(404, b"not found", "text/plain")

        def log_message(self, *args):  # quiet
            pass
    return Handler


def serve(target: str, host: str = "0.0.0.0", port: int = 8040) -> None:
    p = Path(target)
    run_json = p / "run.json" if p.is_dir() or not p.suffix else p
    server = ThreadingHTTPServer((host, port), make_handler(run_json))
    print(f"serving {run_json} at http://{host}:{port}/  (dashboard)  /replay  /run.json", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
