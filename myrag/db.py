"""
SQLite query log — every question, answer, timestamp, and latency in one queryable DB.

This is the analysis surface: to improve the model you need the evidence. With this you
can run plain SQL, e.g.
    SELECT question, total_s FROM queries ORDER BY total_s DESC LIMIT 10;   -- slowest
    SELECT question FROM queries WHERE refused = 1;                          -- couldn't answer
    SELECT AVG(total_s), AVG(retrieve_s), AVG(generate_s) FROM queries;      -- where time goes

WAL mode is on, so you can query the DB (read) while the app is still writing to it.
"""
from __future__ import annotations
import json
import os
import sqlite3

from myrag.obs import get_logger

log = get_logger("myrag.db")

from myrag import config

DB_PATH = str(config.DB_PATH)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL,          -- ISO timestamp of the question
    question    TEXT    NOT NULL,
    answer      TEXT,
    refused     INTEGER DEFAULT 0,         -- 1 = model declined (no grounded answer)
    n_hits      INTEGER,
    sources     TEXT,                      -- comma-joined source docs used
    retrieve_s  REAL,                      -- time to retrieve + rerank
    generate_s  REAL,                      -- time for the LLM to answer
    total_s     REAL,
    model       TEXT,
    temperature REAL,
    hits_json   TEXT                       -- full retrieved chunks (for deep analysis)
);
"""


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL;")   # concurrent reads while the app writes
    return conn


def init_db() -> None:
    with _connect() as c:
        c.executescript(_SCHEMA)


def log_query(rec: dict) -> None:
    """Insert one answered question. `rec` is the dict RagPipeline.ask() returns."""
    from myrag.core.generate import REFUSAL
    refused = 1 if REFUSAL.lower() in (rec.get("answer") or "").lower() else 0
    try:
        with _connect() as c:
            c.execute(
                """INSERT INTO queries
                   (ts, question, answer, refused, n_hits, sources,
                    retrieve_s, generate_s, total_s, model, temperature, hits_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rec["ts"], rec["query"], rec["answer"], refused, rec["n_hits"],
                 ", ".join(rec["sources"]), rec["timing"]["retrieve_s"],
                 rec["timing"]["generate_s"], rec["timing"]["total_s"], rec["model"],
                 rec.get("temperature", 0.0), json.dumps(rec["hits"], ensure_ascii=False)),
            )
    except Exception as e:                     # logging must never break answering
        log.warning(f"db log failed: {e}")


def recent(limit: int = 50) -> list[dict]:
    """Most recent queries, newest first — for the History view / analysis."""
    with _connect() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            """SELECT id, ts, question, answer, refused, total_s, retrieve_s,
                      generate_s, n_hits, sources, model
               FROM queries ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]


def stats() -> dict:
    """Quick aggregates for the dashboard."""
    with _connect() as c:
        row = c.execute(
            """SELECT COUNT(*) n, AVG(total_s) avg_total, MAX(total_s) max_total,
                      SUM(refused) refused FROM queries""").fetchone()
    return {"count": row[0] or 0, "avg_total": round(row[1] or 0, 1),
            "max_total": round(row[2] or 0, 1), "refused": row[3] or 0}
