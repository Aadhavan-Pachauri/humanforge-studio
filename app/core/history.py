"""Local SQLite run history."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from app.config import settings

_LOCK = threading.RLock()
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    title TEXT NOT NULL,
    input_text TEXT NOT NULL,
    output_text TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_kind ON runs(kind);
"""


@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    settings.ensure_dirs()
    con = sqlite3.connect(settings.history_db, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(_SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with _LOCK, _conn() as con:
        con.executescript(_SCHEMA)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _title_from(text: str) -> str:
    line = " ".join(text.strip().split())[:72]
    return line + ("..." if len(line) >= 72 else "")


def add_run(
    kind: str,
    input_text: str,
    output_text: str,
    meta: dict[str, Any] | None = None,
    title: str | None = None,
) -> int:
    with _LOCK, _conn() as con:
        cur = con.execute(
            "INSERT INTO runs(kind, created_at, title, input_text, output_text, meta) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                kind,
                _now(),
                title or _title_from(input_text),
                input_text,
                output_text,
                json.dumps(meta or {}),
            ),
        )
        return int(cur.lastrowid)


def list_runs(limit: int = 30, offset: int = 0, kind: str | None = None, q: str | None = None) -> list[dict]:
    sql = "SELECT id, kind, created_at, title, input_text, output_text, meta FROM runs"
    where, args = [], []
    if kind:
        where.append("kind = ?")
        args.append(kind)
    if q:
        where.append("(title LIKE ? OR input_text LIKE ? OR output_text LIKE ?)")
        args.extend([f"%{q}%"] * 3)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    args.extend([limit, offset])
    with _conn() as con:
        rows = con.execute(sql, args).fetchall()
    return [_row(r) for r in rows]


def get_run(run_id: int) -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        return None
    item = _row(row)
    item["input_text"] = row["input_text"]
    item["output_text"] = row["output_text"]
    return item


def delete_run(run_id: int) -> bool:
    with _LOCK, _conn() as con:
        cur = con.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return cur.rowcount > 0


def clear_runs() -> int:
    with _LOCK, _conn() as con:
        cur = con.execute("DELETE FROM runs")
        return cur.rowcount


def export_runs() -> list[dict]:
    with _conn() as con:
        rows = con.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
    return [{**dict(r), "meta": json.loads(r["meta"] or "{}")} for r in rows]


def counts_by_kind() -> dict[str, int]:
    with _conn() as con:
        rows = con.execute("SELECT kind, COUNT(*) n FROM runs GROUP BY kind").fetchall()
    return {r["kind"]: r["n"] for r in rows}


def _row(r: sqlite3.Row) -> dict:
    meta = {}
    try:
        meta = json.loads(r["meta"] or "{}")
    except json.JSONDecodeError:
        pass
    return {
        "id": r["id"],
        "kind": r["kind"],
        "created_at": r["created_at"],
        "title": r["title"],
        "input_preview": (r["input_text"] or "")[:220],
        "output_preview": (r["output_text"] or "")[:220],
        "meta": meta,
    }
