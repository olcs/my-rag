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
    hits_json   TEXT,                      -- full retrieved chunks (for deep analysis)
    feedback         TEXT,                 -- 'like' | 'dislike' | NULL (not rated yet)
    feedback_comment TEXT                  -- why it was disliked, when given
);
"""

# Columns added after the table's original release — kept as an idempotent migration so
# an existing rag_logs.db from before this feature still works without wiping history.
_MIGRATIONS = [
    ("feedback", "TEXT"),
    ("feedback_comment", "TEXT"),
]


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL;")   # concurrent reads while the app writes
    return conn


def init_db() -> None:
    with _connect() as c:
        c.executescript(_SCHEMA)
        existing = {row[1] for row in c.execute("PRAGMA table_info(queries)")}
        for col, coltype in _MIGRATIONS:
            if col not in existing:
                c.execute(f"ALTER TABLE queries ADD COLUMN {col} {coltype}")


def log_query(rec: dict) -> int | None:
    """Insert one answered question. `rec` is the dict RagPipeline.ask() returns.
    Returns the new row's id (used to attach like/dislike feedback later), or None
    if logging failed — logging must never break answering."""
    from myrag.core.generate import REFUSAL
    # Fuzzy: the LLM sometimes paraphrases the refusal ("couldn't find any information
    # about X in the provided documents") — count those too, or the analytics undercount.
    a = (rec.get("answer") or "").lower()
    _refusal_marks = (REFUSAL.lower(), "couldn't find", "could not find",
                      "don't have information", "do not have information",
                      "no information about")
    refused = 1 if any(m in a for m in _refusal_marks) else 0
    try:
        with _connect() as c:
            cur = c.execute(                                                                            
                """INSERT INTO queries
                   (ts, question, answer, refused, n_hits, sources,
                    retrieve_s, generate_s, total_s, model, temperature, hits_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rec["ts"], rec["query"], rec["answer"], refused, rec["n_hits"],
                 ", ".join(rec["sources"]), rec["timing"]["retrieve_s"],
                 rec["timing"]["generate_s"], rec["timing"]["total_s"], rec["model"],
                 rec.get("temperature", 0.0), json.dumps(rec["hits"], ensure_ascii=False)),
            )
            return cur.lastrowid
    except Exception as e:                     # logging must never break answering
        log.warning(f"db log failed: {e}")
        return None


def log_feedback(query_id: int, vote: str, comment: str | None = None) -> None:
    """Attach a like/dislike (+ optional reason) to a previously logged answer."""
    assert vote in ("like", "dislike")
    try:
        with _connect() as c:
            c.execute("UPDATE queries SET feedback = ?, feedback_comment = ? WHERE id = ?",
                      (vote, comment, query_id))
    except Exception as e:
        log.warning(f"feedback log failed: {e}")


def recent(limit: int = 50) -> list[dict]:
    """Most recent queries, newest first — for the History view / analysis."""
    with _connect() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            """SELECT id, ts, question, answer, refused, total_s, retrieve_s,
                      generate_s, n_hits, sources, model, feedback, feedback_comment
               FROM queries ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]


def stats() -> dict:
    """Quick aggregates for the dashboard."""
    with _connect() as c:
        row = c.execute(
            """SELECT COUNT(*) n, AVG(total_s) avg_total, MAX(total_s) max_total,
                      SUM(refused) refused,
                      SUM(CASE WHEN feedback = 'like' THEN 1 ELSE 0 END) likes,
                      SUM(CASE WHEN feedback = 'dislike' THEN 1 ELSE 0 END) dislikes
               FROM queries""").fetchone()
    return {"count": row[0] or 0, "avg_total": round(row[1] or 0, 1),
            "max_total": round(row[2] or 0, 1), "refused": row[3] or 0,
            "likes": row[4] or 0, "dislikes": row[5] or 0}
