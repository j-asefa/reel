"""The server's own state: one SQLite file. Everything in it except jobs (not built yet) can be rebuilt from the
run directories, which stay the record."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional


def state_dir() -> Path:
    if os.environ.get("REEL_STATE"):
        return Path(os.environ["REEL_STATE"])
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "reel"


class Index:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else state_dir() / "index.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL,
            id_source TEXT NOT NULL, rental TEXT, stall_after_s REAL NOT NULL, registered_unix REAL NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, at REAL, run_id TEXT, source TEXT NOT NULL,
            kind TEXT NOT NULL, severity TEXT NOT NULL, summary TEXT NOT NULL, data TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, run_id TEXT, run_dir TEXT NOT NULL,
            args TEXT NOT NULL, command TEXT NOT NULL, state TEXT NOT NULL, pid INTEGER, pstart TEXT,
            created_unix REAL NOT NULL, ended_unix REAL, exit_code INTEGER, note TEXT, caveats TEXT NOT NULL)""")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        if self.db.execute("SELECT 1 FROM meta WHERE key='epoch'").fetchone() is None:
            import uuid
            self.db.execute("INSERT INTO meta VALUES ('epoch', ?)", (uuid.uuid4().hex[:12],))

    @property
    def epoch(self) -> str:
        return self.db.execute("SELECT value FROM meta WHERE key='epoch'").fetchone()[0]

    # ---- events
    def add_event(self, id: str, at, run_id, source: str, kind: str, severity: str, summary: str, data: dict) -> bool:
        cur = self.db.execute("INSERT OR IGNORE INTO events (id, at, run_id, source, kind, severity, summary, data) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                              (id, at, run_id, source, kind, severity, summary, json.dumps(data)))
        return cur.rowcount == 1

    def events_after(self, after_seq: int, run_id=None, kinds=None, limit: int = 100) -> list[dict]:
        q, args = "SELECT * FROM events WHERE seq > ?", [int(after_seq)]
        if run_id:
            q += " AND run_id = ?"
            args.append(run_id)
        if kinds:
            q += f" AND kind IN ({','.join('?' * len(kinds))})"
            args += list(kinds)
        rows = self.db.execute(q + " ORDER BY seq LIMIT ?", args + [int(limit)]).fetchall()
        return [dict(r, data=json.loads(r["data"])) for r in map(dict, rows)]

    def last_seq(self) -> int:
        return self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()[0]

    # ---- jobs
    def add_job(self, **row) -> None:
        row = dict(row, args=json.dumps(row["args"], sort_keys=True), command=json.dumps(row["command"]),
                   caveats=json.dumps(row.get("caveats") or []))
        cols = ("job_id", "request_id", "kind", "run_id", "run_dir", "args", "command", "state", "created_unix", "caveats")
        self.db.execute(f"INSERT INTO jobs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", [row[c] for c in cols])

    def update_job(self, job_id: str, **fields) -> None:
        if fields:
            self.db.execute(f"UPDATE jobs SET {', '.join(k + ' = ?' for k in fields)} WHERE job_id = ?",
                            list(fields.values()) + [job_id])

    def job(self, job_id=None, request_id=None):
        key, val = ("job_id", job_id) if job_id else ("request_id", request_id)
        return self._job(self.db.execute(f"SELECT * FROM jobs WHERE {key} = ?", (val,)).fetchone())

    def jobs(self, run_dir=None, states=None) -> list[dict]:
        q, args = "SELECT * FROM jobs WHERE 1=1", []
        if run_dir:
            q += " AND run_dir = ?"
            args.append(run_dir)
        if states:
            q += f" AND state IN ({','.join('?' * len(states))})"
            args += list(states)
        return [self._job(r) for r in self.db.execute(q + " ORDER BY created_unix, job_id", args)]

    @staticmethod
    def _job(row):
        if row is None:
            return None
        d = dict(row)
        for k in ("args", "command", "caveats"):
            d[k] = json.loads(d[k])
        return d

    def put_run(self, run_id: str, name: str, kind: str, path: str, id_source: str, rental: Optional[dict],
                stall_after_s: float) -> bool:
        """Insert or update a registration. True when the run was already registered."""
        known = self.get_run(run_id) is not None
        self.db.execute(
            """INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(run_id) DO UPDATE SET name=excluded.name, kind=excluded.kind, path=excluded.path,
               id_source=excluded.id_source, rental=excluded.rental, stall_after_s=excluded.stall_after_s""",
            (run_id, name, kind, path, id_source, json.dumps(rental) if rental else None, stall_after_s, time.time()))
        return known

    def get_run(self, run_id: str) -> Optional[dict]:
        row = self.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row(row)

    def runs(self) -> list[dict]:
        return [self._row(r) for r in self.db.execute("SELECT * FROM runs ORDER BY registered_unix, run_id")]

    @staticmethod
    def _row(row) -> Optional[dict]:
        if row is None:
            return None
        d = dict(row)
        d["rental"] = json.loads(d["rental"]) if d["rental"] else None
        return d
