"""The app's side of reel: a small HTTP API over the same functions the MCP tools call, and one page that draws
them. ``reel serve`` starts it in a browser and ``reel app`` in a window of its own.

It listens on this machine only unless told otherwise, and every request has to carry the server's token. The
token is why: this API can start jobs and, when spending is allowed, rent machines, and without it any web page
open in the same browser could ask ``127.0.0.1`` to do so. The address ``reel serve`` prints carries the token
once; opening it sets a cookie and the page works from then on.
"""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from . import analyse, compare, events, jobs, notify, orchestrate, runs, track, train
from .index import Index, state_dir

PAGE = Path(__file__).parent / "app.html"
LOCAL = ("127.0.0.1", "localhost", "[::1]")
SIGN_IN = ("<!doctype html><title>reel</title><body style='font:15px system-ui;margin:3em'><h1>reel</h1>"
           "<p>Open the address reel printed when it started: it carries the sign-in token.</p>"
           "<p>Run <code>reel serve</code> again to see it.</p>")


def app_token() -> str:
    """The server's sign-in token: made once, kept in the state folder where only this user can read it."""
    path = state_dir() / "app-token"
    try:
        found = path.read_text().strip()
        if len(found) >= 32:
            return found
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text(token + "\n")
    return token


def build(index: Optional[Index] = None, token: Optional[str] = None, local_only: bool = True) -> Starlette:
    """``token``: when given, every request must carry it (cookie ``reel_token`` or header ``X-Reel-Token``), a
    POST must come from this page, and with ``local_only`` the request must name this machine as its host. Without
    a token nothing is checked: that is for tests and for embedding, never for ``serve``."""
    index = index or Index()

    def signed(request: Request) -> bool:
        given = request.headers.get("x-reel-token") or request.cookies.get("reel_token") or ""
        return bool(token) and secrets.compare_digest(given, token)

    def refused(request: Request) -> Optional[Response]:
        if token is None:
            return None
        host = request.headers.get("host", "")
        if local_only and host.rsplit(":", 1)[0] not in LOCAL:   # a name that resolves here but is not ours
            return JSONResponse({"error": "this address is not one reel answers to"}, status_code=403)
        if not signed(request):
            return JSONResponse({"error": "sign in: open the address reel printed when it started"}, status_code=401)
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and urlparse(origin).netloc != host:
            return JSONResponse({"error": "this request did not come from reel's own page"}, status_code=403)
        return None

    def page(request: Request) -> Response:
        if token is None:
            return HTMLResponse(PAGE.read_text())
        given = request.query_params.get("token")
        if given and secrets.compare_digest(given, token):       # the printed address: keep the token out of the bar
            out = RedirectResponse("/", status_code=303)
            out.set_cookie("reel_token", token, httponly=True, samesite="strict", max_age=60 * 60 * 24 * 365)
            return out
        no = refused(request)
        if no is not None:
            return HTMLResponse(SIGN_IN, status_code=no.status_code)
        return HTMLResponse(PAGE.read_text())

    def reply(model) -> JSONResponse:
        return JSONResponse(json.loads(model.model_dump_json(by_alias=True)))

    def guarded(fn):
        async def handler(request: Request) -> Response:
            no = refused(request)
            if no is not None:
                return no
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

    def setup(request, body):
        from . import doctor
        report = doctor.check(q(request, "deep", int, 0) == 1)
        report["can_allow_spend_here"] = local_only                 # the switch below exists only on a local server
        if local_only and report["ready"] and not report["spend_allowed"]:
            # on the owner's own page the switch is a button, not an environment variable
            report["next"] = [f"ready to plan runs on {', '.join(report['ready'])}. This app may not rent yet: allow it here, "
                              "and each run still shows its cost and asks first"]
        return JSONResponse(report)

    def spend(request, body):
        """The owner's switch, for this process: the person at this machine's own page allows or stops renting. It
        does not reach the MCP server, which is another process with its own switch."""
        if not local_only:
            raise runs.ReelError("spending can only be switched from the machine reel runs on; start the server with "
                                 "REEL_ALLOW_SPEND=1 instead")
        if body.get("allow"):
            os.environ["REEL_ALLOW_SPEND"] = "1"
        else:
            os.environ.pop("REEL_ALLOW_SPEND", None)
        return JSONResponse({"spend_allowed": orchestrate.spend_allowed()})

    def sample(request, body):
        from circuitreel import templates
        found = templates.sample()
        return JSONResponse({"data": str(found["data"]), "probes": str(found["probes"]),
                             "templates": sorted(templates.available()), "modal_prices": orchestrate.MODAL_PRICES})

    def preflight(request, body):
        from . import preflight as pf
        return JSONResponse(pf.check(index, body["model"], body["data"], body.get("steps"), body.get("cloud"), body.get("gpu"),
                                     body.get("usd_per_hour"), body.get("args")))

    def train_here(request, body):
        """A LoRA fine-tune on this machine, with nothing rented: the template, the files where they are, and a
        probe on this machine when training ends. The run's folder is made here, under reel's state."""
        import time as _time
        name = "local-" + _time.strftime("%Y%m%d-%H%M%S")
        run_dir = state_dir() / "local" / name
        args = [str(a) for a in body.get("args") or []] + ["--probe-after"]
        job = train.start_training(index, str(run_dir), body["request_id"], template=body.get("template", "lora"), args=args,
                                   skip_preflight=bool(body.get("skip_preflight")))
        return JSONResponse({"schema": "reel.train_here/1", "name": name, "run_dir": str(run_dir),
                             "job": json.loads(job.model_dump_json(by_alias=True))})

    LAUNCH = ("gpu", "max_hours", "budget_usd", "script", "template", "args", "cloud", "setup", "weights", "confirm_spend",
              "usd_per_hour", "probe", "follow_gpu", "follow_usd_per_hour", "files", "pass_env", "skip_preflight")

    def launch(request, body):
        given = {k: body[k] for k in LAUNCH if body.get(k) not in (None, "")}
        return reply(orchestrate.launch(index, body["request_id"], **given))

    def launch_probe(request, body):
        keys = ("gpu", "max_hours", "budget_usd", "cloud", "mode", "retention", "stopping", "confirm_spend", "usd_per_hour")
        return reply(orchestrate.launch_probe(index, body["request_id"], rid(request),
                                              **{k: body[k] for k in keys if body.get(k) not in (None, "")}))

    def list_runs(request, body):
        events.sync(index)                                       # a launched run registers itself here, once it exists
        return reply(runs.list_runs(index, q(request, "state")))

    def launches(request, body):
        """Launches that have not ended, for the stretch before a run exists: the machine is being rented or is
        booting, and there is nothing recorded to show yet."""
        rows = []
        for job in index.jobs(states=jobs.HOLDING):
            if job["kind"] not in ("launch", "train"):
                continue
            job = jobs.resolve(index, job)
            record = runs._json(Path(job["run_dir"]) / "launch.json") or {}
            if job["state"] in jobs.HOLDING:
                local = job["kind"] == "train"
                rows.append({"job_id": job["job_id"], "cluster": Path(job["run_dir"]).name,
                             "state": "loading the model" if local else record.get("state") or job["state"],
                             "cloud": "this machine" if local else record.get("cloud"), "gpu": record.get("gpu"),
                             "started_unix": job["created_unix"] if local else record.get("started_unix"),
                             "run_id": job["run_id"]})
        return JSONResponse({"schema": "reel.launches/1", "launches": rows})

    routes = [
        Route("/", page),
        Route("/api/launches", guarded(launches)),
        Route("/api/setup", guarded(setup)),
        Route("/api/notices", guarded(lambda r, b: JSONResponse(notify.since(index, q(r, "after_seq", int))))),
        Route("/api/spend", guarded(spend), methods=["POST"]),
        Route("/api/sample", guarded(sample)),
        Route("/api/launch", guarded(launch), methods=["POST"]),
        Route("/api/preflight", guarded(preflight), methods=["POST"]),
        Route("/api/train_here", guarded(train_here), methods=["POST"]),
        Route("/api/runs/{run_id}/launch_probe", guarded(launch_probe), methods=["POST"]),
        Route("/api/terminate", guarded(lambda r, b: reply(orchestrate.terminate(index, b["cluster"], b["request_id"]))),
              methods=["POST"]),
        Route("/api/runs", guarded(list_runs)),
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
            index, rid(r), b["request_id"], b["out_dir"], b.get("step"), b.get("merge", True), b.get("device"), b.get("gguf")))),
              methods=["POST"]),
        Route("/api/compare", guarded(lambda r, b: JSONResponse(compare.compare(index, q(r, "a", str, ""), q(r, "b", str, ""))))),
        Route("/api/runs/{run_id}/exports", guarded(lambda r, b: JSONResponse(analyse.exports(index, rid(r))))),
        Route("/api/runs/{run_id}/replies", guarded(lambda r, b: JSONResponse(analyse.replies(index, rid(r))))),
        Route("/api/runs/{run_id}/replies", guarded(lambda r, b: reply(analyse.start_replies(
            index, rid(r), b["request_id"], b.get("prompts"), b.get("how", "raw"), b.get("max_new_tokens", 48), b.get("device")))),
              methods=["POST"]),
        Route("/api/runs/{run_id}/track", guarded(lambda r, b: reply(track.send_to_tracker(
            index, rid(r), b.get("tracker"), b.get("project"), b.get("tracking_uri")))), methods=["POST"]),
        Route("/api/train", guarded(lambda r, b: reply(train.start_training(
            index, b["run_dir"], b["request_id"], b.get("script"), b.get("template"), b.get("args"), b.get("python"),
            b.get("env"), bool(b.get("skip_preflight"))))), methods=["POST"]),
        Route("/api/offers", guarded(lambda r, b: reply(orchestrate.list_offers(q(r, "gpu", str, ""), q(r, "cloud"))))),
        Route("/api/events", guarded(list_events)),
        Route("/api/jobs/{job_id}", guarded(lambda r, b: reply(jobs.status(index, r.path_params["job_id"])))),
        Route("/api/jobs/{job_id}/cancel", guarded(lambda r, b: reply(jobs.cancel(index, r.path_params["job_id"]))),
              methods=["POST"]),
    ]
    return Starlette(routes=routes)


def address(host: str, port: int, token: str) -> str:
    return f"http://{host}:{port}/?token={token}"


def serve(host: str = "127.0.0.1", port: int = 8377) -> None:
    import uvicorn
    token, local = app_token(), host in ("127.0.0.1", "localhost", "::1")
    print(f"reel: open {address(host, port, token)}", flush=True)
    print("reel: that address signs this browser in. " + ("It answers on this machine only." if local else
          f"It answers on {host}: anyone who has the address can start jobs here."), flush=True)
    uvicorn.run(build(token=token, local_only=local), host=host, port=port, log_level="warning")
