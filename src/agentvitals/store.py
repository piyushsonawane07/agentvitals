"""One SQLite file. Agents write to it as they run and the dashboard reads it, so the two can
be separate programs and nothing has to be flushed."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL,
  started REAL NOT NULL, ended REAL, input TEXT, output TEXT, error TEXT,
  tags TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS runs_started ON runs(started);
CREATE TABLE IF NOT EXISTS spans (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  parent_id TEXT, kind TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL,
  started REAL NOT NULL, ended REAL, input TEXT, output TEXT, error TEXT, model TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cache_read INTEGER, cache_write INTEGER,
  cost REAL, attrs TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS spans_run ON spans(run_id, started);
CREATE TABLE IF NOT EXISTS evals (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, created REAL NOT NULL, judge TEXT NOT NULL,
  dataset TEXT, items TEXT NOT NULL
);
"""

TOTALS = """
  SELECT r.*, COUNT(s.id) AS spans,
    SUM(s.kind='llm') AS llm_calls, SUM(s.kind='tool') AS tool_calls,
    SUM(s.input_tokens) AS input_tokens, SUM(s.output_tokens) AS output_tokens, SUM(s.cost) AS cost,
    SUM(s.kind='llm' AND s.cost IS NULL AND s.status!='running') AS unpriced,
    MAX(COALESCE(s.ended, s.started)) AS last_seen"""

# A run with no news for this long whose program never said it ended.
STALLED_AFTER = 600


def default_path() -> Path:
    env = os.environ.get("AGENTVITALS_DB")
    return Path(env) if env else Path.home() / ".agentvitals" / "traces.db"


class NotFound(LookupError):
    pass


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._warned = False
        self._connect()

    def _connect(self) -> None:
        self._pid = os.getpid()
        self._db = sqlite3.connect(
            self.path, timeout=5, check_same_thread=False, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def _exec(self, sql: str, args: Any = ()) -> list[sqlite3.Row]:
        with self._lock:
            if os.getpid() != self._pid:  # a SQLite connection must not cross a fork
                self._connect()
            return self._db.execute(sql, args).fetchall()

    def write(self, sql: str, args: Any = ()) -> None:
        """Tracing must never break the agent it watches, so a failed write only warns."""
        try:
            self._exec(sql, args)
        except sqlite3.Error as e:
            if not self._warned:
                self._warned = True
                print(f"agentvitals: could not save to {self.path}: {e}", file=sys.stderr)

    def insert(self, table: str, row: dict) -> None:
        cols = ", ".join(row)
        self.write(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})", [*row.values()])

    def update(self, table: str, id: str, row: dict) -> None:
        sets = ", ".join(f"{k}=?" for k in row)
        self.write(f"UPDATE {table} SET {sets} WHERE id=?", [*row.values(), id])

    # Reading

    def _resolve(self, table: str, ref: str, order: str) -> str:
        if ref == "latest":
            rows = self._exec(f"SELECT id FROM {table} ORDER BY {order} DESC, rowid DESC LIMIT 1")
        else:
            # A full id, then the newest with that name, then the start of an id. Names go before
            # partial ids because a short name such as "b" also starts many ids.
            rows = self._exec(f"SELECT id FROM {table} WHERE id=?", [ref]) or self._exec(
                f"SELECT id FROM {table} WHERE name=? ORDER BY {order} DESC, rowid DESC LIMIT 1", [ref]
            )
            if not rows and len(ref) >= 4:
                rows = self._exec(
                    f"SELECT id FROM {table} WHERE substr(id, 1, ?)=? LIMIT 2", [len(ref), ref]
                )
            if len(rows) > 1:
                raise NotFound(f"{ref!r} matches more than one, use more characters")
        if not rows:
            raise NotFound(f"no {table[:-1]} {ref!r} in {self.path}")
        return rows[0]["id"]

    def runs(self, limit: int = 200, evals: bool = True) -> list[dict]:
        rows = self._exec(
            f"""{TOTALS}
               FROM (SELECT * FROM runs WHERE ? OR tags NOT LIKE '["eval",%'
                     ORDER BY started DESC, rowid DESC LIMIT ?) r
               LEFT JOIN spans s ON s.run_id = r.id
               GROUP BY r.id ORDER BY r.started DESC""",
            [evals, limit],
        )
        return [self._run_row(r) for r in rows]

    def _run_row(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        d["tags"] = json.loads(d["tags"])
        for k in ("llm_calls", "tool_calls", "input_tokens", "output_tokens", "unpriced"):
            d[k] = d[k] or 0
        seen = d.pop("last_seen") or d["started"]
        if d["status"] == "running" and time.time() - seen > STALLED_AFTER:
            d["status"] = "stalled"
        d["duration"] = (d["ended"] or seen) - d["started"]
        return d

    def run(self, ref: str) -> dict:
        id = self._resolve("runs", ref, "started")
        row = self._exec(
            f"""{TOTALS}
               FROM runs r LEFT JOIN spans s ON s.run_id = r.id WHERE r.id=? GROUP BY r.id""",
            [id],
        )[0]
        out = self._run_row(row)
        spans = self._exec("SELECT * FROM spans WHERE run_id=? ORDER BY started, rowid", [id])
        out["spans"] = [{**dict(s), "attrs": json.loads(s["attrs"])} for s in spans]
        return out

    def delete_run(self, ref: str) -> str:
        id = self._resolve("runs", ref, "started")
        self._exec("DELETE FROM runs WHERE id=?", [id])
        return id

    def save_eval(self, e: dict) -> None:
        # Not `write`: losing a paid evaluation silently would be worse than an error.
        self._exec(
            "INSERT INTO evals (id, name, created, judge, dataset, items) VALUES (?,?,?,?,?,?)",
            [e["id"], e["name"], e["created"], e["judge"], e["dataset"], json.dumps(e["items"])],
        )

    def evals(self) -> list[dict]:
        rows = self._exec("SELECT * FROM evals ORDER BY created DESC, rowid DESC")
        return [{**dict(r), "items": json.loads(r["items"])} for r in rows]

    def eval(self, ref: str) -> dict:
        id = self._resolve("evals", ref, "created")
        r = self._exec("SELECT * FROM evals WHERE id=?", [id])[0]
        return {**dict(r), "items": json.loads(r["items"])}
