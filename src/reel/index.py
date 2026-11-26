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
