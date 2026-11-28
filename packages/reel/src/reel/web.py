"""The app's side of reel: a small HTTP API over the same functions the MCP tools call, and one page that draws
them. ``reel serve`` starts it. It listens on this machine only unless told otherwise, and has no sign-in."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from . import analyse, events, jobs, orchestrate, runs, track, train
from .index import Index

PAGE = Path(__file__).parent / "app.html"


def build(index: Optional[Index] = None) -> Starlette:
    index = index or Index()

    def reply(model) -> JSONResponse:
        return JSONResponse(json.loads(model.model_dump_json(by_alias=True)))

    def guarded(fn):
        async def handler(request: Request) -> Response:
            try:
                body = await request.json() if request.method == "POST" and await request.body() else {}
                return fn(request, body)
            except runs.ReelError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            except (ValueError, TypeError) as e:                 # a malformed query or body
                return JSONResponse({"error": f"bad request: {e}"}, status_code=400)
        return handler

    def q(request, name, cast=str, default=None):
        value = request.query_params.get(name)
        return default if value in (None, "") else cast(value)

    rid = lambda request: request.path_params["run_id"]          # noqa: E731

    def list_events(request, body):
        events.sync(index)
        rows = index.events_after(q(request, "after", int, 0), q(request, "run_id"), None, q(request, "limit", int, 200))
        return JSONResponse({"schema": "reel.events/1", "epoch": index.epoch, "events": rows,
                             "next_seq": rows[-1]["seq"] if rows else q(request, "after", int, 0)})

    def dashboard(request, body):
        _, run_dir, _, _, _ = runs._open(index, rid(request))
        path = run_dir / "dashboard.html"
        if not path.exists():
            raise runs.ReelError("this run has no circuitreel dashboard yet; it is written when a probe finishes")
        return FileResponse(path, media_type="text/html")

    routes = [
        Route("/", lambda request: HTMLResponse(PAGE.read_text())),
        Route("/api/runs", guarded(lambda r, b: reply(runs.list_runs(index, q(r, "state"))))),
        Route("/api/runs", guarded(lambda r, b: reply(runs.register_run(index, b["path"], b.get("name"), b.get("rental")))),
              methods=["POST"]),
        Route("/api/runs/{run_id}", guarded(lambda r, b: reply(runs.run_status(index, rid(r))))),
        Route("/api/runs/{run_id}/findings", guarded(lambda r, b: reply(runs.findings(index, rid(r))))),
        Route("/api/runs/{run_id}/series", guarded(lambda r, b: reply(runs.series(
            index, rid(r), [n for n in q(r, "names", str, "").split(",") if n], q(r, "from_step", int), q(r, "to_step", int),
            q(r, "max_points", int, 300))))),
        Route("/api/runs/{run_id}/probe_curve", guarded(lambda r, b: reply(runs.probe_curve(index, rid(r), q(r, "record", str, "newest"))))),
        Route("/api/runs/{run_id}/verdicts", guarded(lambda r, b: reply(analyse.verdicts(
            index, rid(r), q(r, "step", int), q(r, "kind", str, "zero"), q(r, "metric", str, "logprob"),
            q(r, "min_effect", float, 0.1), q(r, "limit", int, 50), q(r, "offset", int, 0))))),
        Route("/api/runs/{run_id}/dashboard", guarded(dashboard)),
        Route("/api/runs/{run_id}/probe", guarded(lambda r, b: reply(analyse.start_probe(
            index, rid(r), b["request_id"], b.get("mode", "answers"), b.get("device"), b.get("checkpoints_dir"),
            b.get("retention", True), b.get("stopping", True)))), methods=["POST"]),
        Route("/api/runs/{run_id}/follow", guarded(lambda r, b: reply(analyse.start_following(
            index, rid(r), b["request_id"], b.get("where", "local"), b.get("device"), b.get("trainer_elsewhere", False)))),
              methods=["POST"]),
        Route("/api/runs/{run_id}/export", guarded(lambda r, b: reply(analyse.start_export(
            index, rid(r), b["request_id"], b["out_dir"], b.get("step"), b.get("merge", True), b.get("device")))),
              methods=["POST"]),
        Route("/api/runs/{run_id}/track", guarded(lambda r, b: reply(track.send_to_tracker(
            index, rid(r), b.get("tracker"), b.get("project"), b.get("tracking_uri")))), methods=["POST"]),
        Route("/api/train", guarded(lambda r, b: reply(train.start_training(
            index, b["run_dir"], b["request_id"], b.get("script"), b.get("template"), b.get("args"), b.get("python"),
            b.get("env")))), methods=["POST"]),
        Route("/api/offers", guarded(lambda r, b: reply(orchestrate.list_offers(q(r, "gpu", str, ""), q(r, "cloud"))))),
        Route("/api/events", guarded(list_events)),
        Route("/api/jobs/{job_id}", guarded(lambda r, b: reply(jobs.status(index, r.path_params["job_id"])))),
        Route("/api/jobs/{job_id}/cancel", guarded(lambda r, b: reply(jobs.cancel(index, r.path_params["job_id"]))),
              methods=["POST"]),
    ]
    return Starlette(routes=routes)


def serve(host: str = "127.0.0.1", port: int = 8377) -> None:
    import uvicorn
    print(f"reel: http://{host}:{port}/  (this machine only unless --host says otherwise; no sign-in)", flush=True)
    uvicorn.run(build(), host=host, port=port, log_level="warning")
