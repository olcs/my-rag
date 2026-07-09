"""
Structured table store — the "zero-hallucination numbers" layer (Text-to-SQL, step 1).

LLMs are unreliable at reading dense spec tables (our eval: exact-value match ~44%). So we
lift every table Docling extracted into a queryable SQLite store and answer numeric/lookup
questions from it EXACTLY, instead of asking the LLM to read a flattened grid.

Schema is generic long-format, so ANY table maps in without a bespoke schema per table:
    table_cells(doc, table_id, row_idx, col_idx, row_header, col_header, value)
  row_header = the row's entity label (e.g. "VHM 01-2")
  col_header = the column's heading  (e.g. "K-factor Imp./l Imp./l")
  value      = the cell              (e.g. "approx. 22,000")

A question like "K-factor of VHM 01-2" then becomes a filter on row_header + col_header.
"""
from __future__ import annotations
import glob
import json
import os
import re
import sqlite3

from myrag.obs import get_logger
from myrag import config

log = get_logger("myrag.tables")

TABLES_DB = str(config.ROOT / "data" / "tables.db")

# Docling sometimes misreads a table-of-contents page (dotted leaders) as a table grid.
# Those "cells" are noise — a real spec question never matches them, but they bloat the
# store, so we drop them at build time. Match a LONG run (4+) of dots so a TOC leader is
# caught but a value's range separator ("0.50 ... 20 l/min", exactly 3 dots) is preserved.
_LEADER = re.compile(r"(?:\.\s*){4,}")


def _is_junk(s: str) -> bool:
    s = (s or "").strip()
    return (not s) or s in {"*", "**", "-"} or bool(_LEADER.search(s))


def _cell(grid, r, c) -> str:
    if r >= len(grid):
        return ""
    row = grid[r]
    x = row[c] if c < len(row) else ""
    return (x.get("text", "") if isinstance(x, dict) else str(x)).strip()


def _clean_entity(s: str) -> str:
    """Strip footnote markers glued onto catalogue numbers by extraction:
    'EQL8100D*' → 'EQL8100D', 'EQL12125Dc' → 'EQL12125D' (trailing lowercase after an
    uppercase/digit code is a superscript footnote, not part of the number)."""
    s = s.strip()
    core = s.split()[0] if s else s
    cleaned = core.rstrip("*")
    if (len(cleaned) >= 5 and any(ch.isdigit() for ch in cleaned)
            and cleaned[-1].islower() and cleaned[:-1] == cleaned[:-1].upper()):
        cleaned = cleaned[:-1]
    return (cleaned + s[len(core):]).strip() if cleaned else s


def _is_banner(row, ncols) -> bool:
    """A spanning title row ('Dual Listed/cULus...' repeated across every column)."""
    vals = [v for v in row if v]
    return len(vals) >= max(2, int(0.7 * ncols)) and len(set(vals)) == 1


_ENTITY_HDR = re.compile(r"catalog(ue)?\s*(number|no)|part\s*(number|no)|model|type\b", re.I)


def _entity_col(col_hdr: list[str], rows: list[list[str]]) -> int:
    """Pick the column holding the row's identity. Prefer a 'Catalogue Number'-style
    header; otherwise the column whose values look most like unique id codes
    (letters+digits). Falls back to column 0 (the classic spec-table layout)."""
    for c, h in enumerate(col_hdr):
        if h and _ENTITY_HDR.search(h):
            return c
    best, best_score = 0, -1.0
    for c in range(len(col_hdr)):
        vals = [r[c] for r in rows if c < len(r) and r[c]]
        if not vals:
            continue
        idlike = sum(1 for v in vals
                     if any(ch.isdigit() for ch in v) and any(ch.isalpha() for ch in v))
        score = idlike / len(vals) + 0.5 * (len(set(vals)) / len(vals))
        if score > best_score:
            best, best_score = c, score
    return best


def _iter_rows(grid):
    """Yield (row_idx, col_idx, row_header, col_header, value) for each data cell.

    Handles real catalog layouts: leading banner rows, multi-row headers (with the
    spanning text repeated into merged cells), and the entity living in ANY column
    (e.g. 'Catalogue Number' in column 1), not just column 0."""
    if not grid or len(grid) < 2:
        return
    ncols = max(len(r) for r in grid)
    cells = [[_cell(grid, r, c) for c in range(ncols)] for r in range(len(grid))]

    top = 0
    while top < len(cells) - 1 and _is_banner(cells[top], ncols):
        top += 1

    # Two header rows when row1 col0 is empty (classic two-level) OR when several
    # columns repeat the same text in both rows (merged spanning headers).
    two = False
    if top + 1 < len(cells):
        shared = sum(1 for c in range(ncols)
                     if cells[top][c] and cells[top][c] == cells[top + 1][c])
        two = (cells[top + 1][0] == "") or (shared >= 2)
    hdr_rows = range(top, top + (2 if two else 1))
    # de-dup repeated spanning text: 'Catalogue Number Catalogue Number' → once
    col_hdr = [" ".join(dict.fromkeys(p for p in (cells[h][c] for h in hdr_rows) if p)).strip()
               for c in range(ncols)]

    data = cells[top + (2 if two else 1):]
    ent = _entity_col(col_hdr, data)
    for i, row in enumerate(data):
        if _is_banner(row, ncols):                    # section banner mid-table → skip
            continue
        row_header = _clean_entity(row[ent])
        if not row_header or _is_junk(row_header):    # blank / TOC dot-leader row → skip
            continue
        r = top + (2 if two else 1) + i
        for c in range(ncols):
            if c == ent:
                continue
            v = row[c]
            if v and not _is_junk(v):
                yield (r, c, row_header, col_hdr[c] or f"col{c}", v)


def _doc_source(proc_dir: str) -> str:
    """Read the source filename from the sibling chunks.json (falls back to dir name)."""
    try:
        chunks = json.load(open(os.path.join(proc_dir, "chunks.json")))
        return chunks[0]["metadata"].get("source", os.path.basename(proc_dir))
    except Exception:
        return os.path.basename(proc_dir)


def build_table_store(db_path: str = TABLES_DB) -> int:
    """(Re)build the SQLite table store from every processed doc's docling.json."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        DROP TABLE IF EXISTS table_cells;
        CREATE TABLE table_cells (
            doc TEXT, table_id INTEGER, row_idx INTEGER, col_idx INTEGER,
            row_header TEXT, col_header TEXT, value TEXT
        );
        CREATE INDEX idx_headers ON table_cells(row_header, col_header);
    """)
    n_docs = n_cells = 0
    for dj in sorted(glob.glob(os.path.join(str(config.PROCESSED_DIR), "*", "docling.json"))):
        proc_dir = os.path.dirname(dj)
        src = _doc_source(proc_dir)
        try:
            doc = json.load(open(dj))
        except Exception as e:
            log.warning(f"skip {dj}: {e}")
            continue
        got = 0
        for ti, t in enumerate(doc.get("tables", [])):
            grid = (t.get("data") or {}).get("grid")
            for (r, c, rh, ch, v) in _iter_rows(grid or []):
                conn.execute("INSERT INTO table_cells VALUES (?,?,?,?,?,?,?)",
                             (src, ti, r, c, rh, ch, v))
                got += 1
        if got:
            n_docs += 1
            n_cells += got
        log.info(f"{src}: {got} table cells")
    conn.commit()
    conn.close()
    log.info(f"table store built: {n_cells} cells from {n_docs} docs → {db_path}")
    return n_cells


def lookup(entity: str | None = None, attribute: str | None = None,
           db_path: str = TABLES_DB, limit: int = 10) -> list[dict]:
    """Exact-value lookup by fuzzy-matching the row entity and/or column attribute."""
    if not os.path.exists(db_path):
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    q = "SELECT doc, row_header, col_header, value FROM table_cells WHERE 1=1"
    args: list = []
    if entity:
        q += " AND lower(row_header) LIKE ?"
        args.append(f"%{entity.lower()}%")
    if attribute:
        q += " AND lower(col_header) LIKE ?"
        args.append(f"%{attribute.lower()}%")
    rows = conn.execute(q + " LIMIT ?", args + [limit]).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── natural-language → exact cell (Text-to-SQL, step 2) ─────────────────────────────────
# We do NOT need an LLM to parse "K-factor of VHM 01-2": the store already knows its own
# vocabulary (row entities like "VHM 01-2", column attributes like "K-factor"). So we match
# the question's tokens against that vocabulary — deterministic, instant, zero hallucination.

_STOP = {"the", "of", "for", "a", "an", "is", "are", "what", "whats", "s", "in", "on",
         "to", "and", "give", "me", "show", "tell", "please", "how",
         "much", "many", "at", "its", "it", "with", "does", "do", "which", "get"}
# NOTE: "value" is deliberately NOT a stopword — parameter tables (GNM 300 P21/P22…)
# have a column literally named "Value"; the entity+attribute dual requirement is
# already the guard against prose questions triggering.


def _toks(s: str) -> list[str]:
    """Lowercase alphanumeric tokens, length ≥ 2 (so bare '1'/'a' don't match everything)."""
    return [t for t in re.split(r"[^a-z0-9]+", (s or "").lower()) if len(t) >= 2]


def _squash(s: str) -> str:
    """Collapse to bare alphanumerics so a full model code survives its punctuation:
    'VHM 02-2' → 'vhm022'. Lets us tell 'VHM 02-1' from 'VHM 02-2' when the tokenizer
    (len≥2) would otherwise drop the distinguishing single-digit suffix."""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _distinct(conn, col: str) -> list[str]:
    return [r[0] for r in conn.execute(f"SELECT DISTINCT {col} FROM table_cells")]


def table_answer(query: str, db_path: str = TABLES_DB) -> dict | None:
    """Answer a spec/lookup question EXACTLY from the table store, or return None.

    Matches the question against the store's row entities + column attributes. Returns a
    hit ONLY when BOTH an entity and an attribute are found — that dual requirement is the
    guard that keeps prose questions ("how do I calibrate it?") from ever triggering.
    """
    if not os.path.exists(db_path):
        return None
    qtoks = set(_toks(query))
    if not qtoks:
        return None

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Entity = the row_header whose significant tokens are ALL present in the question.
    # Ranking signals (strongest first): (1) the full squashed code appears verbatim in the
    # question — 'vhm022' distinguishes VHM 02-2 from VHM 02-1; (2) a matched token bears a
    # digit (spec entities are model codes, so this beats a generic 'flow'/'range' row);
    # then more tokens, then longer.
    qsquash = _squash(query)
    best_entity, best_key = None, None
    for rh in _distinct(conn, "row_header"):
        sig = [t for t in _toks(rh) if t not in _STOP]
        if not sig:
            continue
        all_present = set(sig).issubset(qtoks)
        # A catalogue-number row may carry extra glued tokens ('EQL12125D /L5470');
        # one unambiguous id token (digits, ≥5 chars) in the question is enough —
        # such tokens never occur in prose by accident.
        id_hit = any(t in qtoks and len(t) >= 5 and any(ch.isdigit() for ch in t)
                     for t in sig)
        if all_present or id_hit:
            exact = _squash(rh) in qsquash
            has_id = any(ch.isdigit() for t in sig for ch in t)
            key = (exact, has_id, all_present, len(sig), sum(len(t) for t in sig))
            if best_key is None or key > best_key:
                best_entity, best_key = rh, key
    if not best_entity:
        conn.close()
        return None

    # Attribute = the entity's OWN column(s) sharing the most tokens with the question.
    # Taking ALL columns at the best overlap returns both "K-factor Imp./l" AND "Imp./Gal"
    # for a bare "K-factor" question, instead of arbitrarily picking one.
    cols = conn.execute(
        "SELECT doc, col_header, value FROM table_cells WHERE row_header = ?",
        (best_entity,)).fetchall()
    conn.close()

    def _attr_score(col_header: str) -> int:
        ov = len({t for t in _toks(col_header) if t not in _STOP} & qtoks)
        # 'P/N' tokenizes to nothing (single letters) — match it squashed ('pn' in the
        # squashed question) so short symbol headers are still addressable.
        sq = _squash(col_header)
        if ov == 0 and len(sq) >= 2 and sq in qsquash:
            ov = 2
        return ov

    scored = [(_attr_score(c["col_header"]), c) for c in cols]
    best_ov = max((s for s, _ in scored), default=0)
    if best_ov < 1:
        # No column named — but if the matched entity is a specific coded row (has a
        # digit) with only a handful of columns, answer with the WHOLE row rather than
        # sending an exact-value question to the LLM (which may pull a lookalike number).
        distinct_cols = list(dict.fromkeys(c["col_header"] for c in cols))
        if best_key and best_key[1] and len(distinct_cols) <= 4:
            cells = [dict(c) for c in cols]
        else:
            return None
    else:
        cells = [dict(c) for s, c in scored if s == best_ov]

    doc = cells[0]["doc"]
    # One line per column — values must stay paired with THEIR OWN header, otherwise a
    # two-column answer (Imp./l vs Imp./Gal.) reads as the wrong number for the wrong unit.
    by_col: dict[str, list[str]] = {}
    for c in cells:
        vs = by_col.setdefault(c["col_header"], [])
        if c["value"] not in vs:
            vs.append(c["value"])
    attr = ", ".join(by_col)
    lines = [f"- **{col}**: {' / '.join(vs)}" for col, vs in by_col.items()]
    text = f"**{best_entity}**:\n" + "\n".join(lines)
    vals = " | ".join(f"{col} = {' / '.join(vs)}" for col, vs in by_col.items())
    return {"entity": best_entity, "attribute": attr, "cells": cells,
            "value": vals, "doc": doc, "text": text}
