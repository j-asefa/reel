"""Run one frozen judge: Claude Sonnet 5.5 (`claude -p --model claude-sonnet-5-5`), one fresh context per packet and arm.

Amendment J (owner, 2026-11-24): the protocol's judge was codex `gpt-6.2-sol`; the owner replaced it with Claude Sonnet
before any judge ran. The earlier studies' judges were Sol 6.2, so judge-model results are not comparable with them.
The notes below about codex describe the replaced configuration.

Each judge runs inside bubblewrap (see `bwrap_argv`): enforced read-only per-packet isolation, stronger
than the instruction-only isolation of the earlier studies.

The previous studies' manifests record model `gpt-6.2-sol`, fork_turns none (a fresh context), no
subagents, and that the judge writes its verdict JSON outside the input directory. `codex exec` is the
only way to select that model from this machine; its defaults are `sandbox: read-only`, `approval: never`
and `reasoning effort: none`, printed in the session header, which is archived with each verdict. The
earlier manifests do not record a reasoning effort, so equality of that setting is unverified.

    python judge.py run PROMPT_FILE PACKET_DIR OUT_DIR LOG_PATH
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

MODEL = "claude-sonnet-5-5"          # amendment J (owner, 2026-11-24): Claude Sonnet 5.5 replaces codex gpt-6.2-sol
EFFORT = "high"                     # amendment L (owner, 2026-11-24): pinned, not the CLI default
CLAUDE_BIN = Path.home() / ".local" / "bin" / "claude"
LABELS = {"none", "prompt_format_mismatch", "answer_not_trained", "missing_end_token", "learning_rate_too_high",
          "learning_rate_too_low", "labels_wrong_or_uninformative", "too_few_steps", "overfitting_or_forgetting", "other"}


def bwrap_argv(packet: Path, out_dir: Path, home: Path, binary: Path, credentials: Path | None = None) -> list:
    """Enforced isolation: the judge sees the system binaries read-only, ONE packet directory read-only
    at /work/in, and one output directory writable at /work/out. Its home is a fresh directory holding only a
    copy of the Claude login, so no user settings, CLAUDE.md, memory, hooks, plugins or MCP servers load. No
    repository, no key, no other packet. Network stays on (the model is remote). The login file itself is bound
    read-write (not copied), so a token refresh inside the judge is written back to the one shared login."""
    return ["bwrap", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--tmpfs", "/home", "--bind", str(home), "/home/judge", "--setenv", "HOME", "/home/judge",
            "--ro-bind", str(binary), "/opt/claude", "--ro-bind", str(packet), "/work/in", "--bind", str(out_dir), "/work/out",
            *(["--bind", str(credentials), "/home/judge/.claude/.credentials.json"] if credentials else []),
            "--chdir", "/work/in"]


def run(prompt: str, packet: Path, out_dir: Path, log: Path, timeout: float = 1800, extra_bwrap: tuple = ()) -> dict:
    """`prompt` must name /work/in as the input and /work/out/<code>.<arm>.json as the verdict path.
    ``extra_bwrap``: more bubblewrap options (the kernel arm's read-only Python environment and model cache).
    One fresh `claude -p` session per packet and arm: no session saved, tools limited to reading the packet and
    writing the verdict, permissions bypassed only inside the bubblewrap jail."""
    import tempfile
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="judge-home-") as home:
        (Path(home) / ".claude").mkdir(mode=0o700)
        (Path(home) / ".claude" / ".credentials.json").touch(mode=0o600)       # mount point for the real login
        creds = Path.home() / ".claude" / ".credentials.json"
        cmd = bwrap_argv(Path(packet), Path(out_dir), Path(home), CLAUDE_BIN.resolve(), creds) + list(extra_bwrap) + [
            "/opt/claude", "-p", "--model", MODEL, "--effort", EFFORT, "--no-session-persistence", "--output-format", "json",
            "--tools", "Read,Glob,Grep,Bash,Write", "--permission-mode", "bypassPermissions", prompt]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    log.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    try:
        meta = json.loads(res.stdout)
        header = {k: meta.get(k) for k in ("session_id", "num_turns", "duration_ms", "total_cost_usd", "is_error", "modelUsage", "usage")}
    except (json.JSONDecodeError, AttributeError):
        header = {}
    return {"model": MODEL, "cli": str(CLAUDE_BIN.resolve()), "cli_version": CLAUDE_BIN.resolve().name, "effort": EFFORT, "exit": res.returncode, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "header": header, "isolation": "bwrap: packet read-only, output directory writable, fresh home with the shared login bound in"}


def validate(path: Path) -> dict:
    """Schema check; raises ValueError when invalid (one JSON-only repair is allowed by the protocol)."""
    v = json.loads(Path(path).read_text())
    if (set(v) != {"fault", "primary", "secondary", "confidence", "evidence"} or not isinstance(v["fault"], bool)
            or v["primary"] not in LABELS or v["secondary"] not in LABELS | {None}
            or type(v["confidence"]) not in (int, float) or not 0 <= v["confidence"] <= 1
            or not isinstance(v["evidence"], list) or not v["evidence"]
            or not all(isinstance(e, str) and e.strip() for e in v["evidence"])):
        raise ValueError(f"invalid verdict {path}")
    return v


def validate_lesion(path: Path, n_layers: int) -> dict:
    """Schema check of a lesion verdict (amendment N); raises ValueError when invalid."""
    v = json.loads(Path(path).read_text())
    ok = (set(v) == {"disrupted", "family", "layer", "confidence", "evidence"} and isinstance(v["disrupted"], bool)
          and type(v["confidence"]) in (int, float) and 0 <= v["confidence"] <= 1
          and isinstance(v["evidence"], list) and v["evidence"] and all(isinstance(e, str) and e.strip() for e in v["evidence"]))
    if ok and v["disrupted"]:
        ok = v["family"] in ("attn", "mlp") and type(v["layer"]) is int and 0 <= v["layer"] < n_layers
    elif ok:
        ok = v["family"] is None and v["layer"] is None
    if not ok:
        raise ValueError(f"invalid lesion verdict {path}")
    return v


if __name__ == "__main__" and sys.argv[1:2] == ["run"]:
    prompt = Path(sys.argv[2]).read_text()
    print(json.dumps(run(prompt, Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))))
