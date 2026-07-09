"""
Smart refine pass — runs AFTER Docling's HybridChunker, BEFORE embedding.

The HybridChunker is structure-aware but has no minimum-size floor and no notion of
"noise", so on real manuals it produces two problems we measured on this corpus:
  1. Procedures shatter — each numbered step becomes its own <40-token chunk, so a
     retrieved step loses its neighbours (the relationship across the page is gone).
  2. TOC / index / legal boilerplate get embedded as if they were content, polluting
     the vector index with lines that match lexically but carry no answer.

This pass fixes both WITHOUT losing anything:
  * classify(): tags every chunk section_type = content | toc | index | boilerplate
  * merge():    greedily fuses consecutive *content* fragments that share a heading,
                up to a token target, so a procedure travels as one chunk.
  * refine():   orchestrates both and sets embed=True only for real content.

Nothing is deleted. toc/index/boilerplate chunks stay in the record (embed=False) so
the routing directory is recoverable later; only real content is vectorised.
"""
from __future__ import annotations
import re
import uuid

from myrag.text_utils import normalize_text

_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # same namespace as the loader

# A fragment shorter than this is too small to stand alone; pack it with same-section
# neighbours. We stop growing a merged chunk once it reaches MERGE_TARGET, and never
# let a merge exceed MERGE_CAP (keeps precision — no accidental giant chunks).
MERGE_MIN = 96
MERGE_TARGET = 256
MERGE_CAP = 384

# ── classification patterns ────────────────────────────────────────────────────────
# Dotted leader lines: "USB communication fault ........... 21"  (TOC entries).
_LEADER = re.compile(r"\.{3,}\s*\d")
# A line that ends in a bare page number, optionally after a dotted leader.
_TOC_LINE = re.compile(r".+?(\.{2,}|\s)\s*\d{1,4}\s*$")
_BOILER = re.compile(
    r"(all rights reserved|any communication or copying|forbidden without|"
    r"reproduction (is )?prohibited|©|\bcopyright\b|proprietary and confidential)",
    re.I,
)

# Extraction-QA: PDF text layers sometimes split a word INSIDE a shell command
# ("conv=noerro r,sync") — served verbatim, that's a broken command in a terminal.
# Flag key=value tokens broken by a space so a human reviews the chunk after ingest.
_SUSPECT_CMD = re.compile(r"\S+=\S*[a-z] [a-z]\S*,\S+")


def _lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def classify(text: str, section: str | None) -> str:
    """content | toc | index | boilerplate — from the chunk's own text + heading."""
    sec = (section or "").strip().lower()
    lines = _lines(text)
    n = len(lines)

    # Heading-driven signals are the strongest.
    if sec in {"contents", "table of contents", "index", "list of figures", "list of tables"}:
        return "index" if sec == "index" else "toc"

    # Boilerplate: legal/confidentiality phrasing in a short block.
    if _BOILER.search(text) and len(text) < 400:
        return "boilerplate"

    # TOC: a high fraction of lines look like "entry .... page-number".
    if n >= 2:
        leaderish = sum(1 for ln in lines if _LEADER.search(ln) or _TOC_LINE.match(ln.strip()))
        if leaderish / n >= 0.4:
            return "toc"
    # Single dotted-leader line (the GNM 300 case) with a page-number tail.
    if n == 1 and _LEADER.search(text):
        return "toc"

    return "content"


def _adjacent(a: dict, b: dict) -> bool:
    """Pages touch or overlap — never merge across a page gap."""
    pa, pb = a["metadata"].get("pages") or [0], b["metadata"].get("pages") or [0]
    return min(pb) - max(pa) <= 1


def _fuse(group: list[dict], source: str, out_index: int, count_tokens) -> dict:
    """Combine a run of content chunks into one record (text joined, meta unioned)."""
    if len(group) == 1:
        return group[0]
    text = normalize_text("\n".join(c["text"] for c in group))
    pages = sorted({p for c in group for p in (c["metadata"].get("pages") or [])})
    images: list[str] = []
    for c in group:
        for im in c.get("images", []):
            if im not in images:
                images.append(im)
    base = dict(group[0]["metadata"])
    base.update({
        "chunk_index": out_index,
        "pages": pages,
        "has_table": any(c["metadata"].get("has_table") for c in group),
        "n_images": len(images),
        "n_chars": len(text),
        "n_tokens": count_tokens(text),
        "merged_from": len(group),
    })
    return {
        "id": str(uuid.uuid5(_NS, f"{source}:merged:{out_index}")),
        "text": text,
        "images": images,
        "metadata": base,
    }


def merge(chunks: list[dict], source: str, count_tokens) -> list[dict]:
    """Rescue undersized content fragments by packing small, page-adjacent neighbours.

    We only merge to escape the "too small to stand alone" problem: a chunk that is
    already >= MERGE_MIN is emitted untouched, and we never pull an adequate chunk into
    a fragment (only fragments < MERGE_MIN are absorbed). This keeps a procedure's
    one-line steps together without gluing unrelated full-size sections.
    """
    out: list[dict] = []
    i = 0
    while i < len(chunks):
        cur = chunks[i]
        # Only content is mergeable; tables and tagged noise are emitted as-is.
        if cur["metadata"].get("section_type") != "content" or cur["metadata"].get("has_table"):
            out.append(cur)
            i += 1
            continue

        group = [cur]
        tok = cur["metadata"]["n_tokens"]
        j = i + 1
        # Rescue mode only when the starting chunk is itself undersized.
        if tok < MERGE_MIN:
            while j < len(chunks) and tok < MERGE_TARGET:
                nxt = chunks[j]
                if (nxt["metadata"].get("section_type") != "content"
                        or nxt["metadata"].get("has_table")
                        or nxt["metadata"]["n_tokens"] >= MERGE_MIN   # don't swallow a healthy chunk
                        or not _adjacent(group[-1], nxt)
                        or tok + nxt["metadata"]["n_tokens"] > MERGE_CAP):
                    break
                group.append(nxt)
                tok += nxt["metadata"]["n_tokens"]
                j += 1

        out.append(_fuse(group, source, len(out), count_tokens))
        i = j
    return out


def refine(chunks: list[dict], source: str, count_tokens) -> list[dict]:
    """Classify → merge → mark embed. Returns refined records; nothing is dropped."""
    for c in chunks:
        c["metadata"]["section_type"] = classify(c["text"], c["metadata"].get("section"))
    merged = merge(chunks, source, count_tokens)
    for c in merged:
        c["metadata"]["embed"] = c["metadata"].get("section_type") == "content"
        suspects = _SUSPECT_CMD.findall(c["text"])
        if suspects:
            c["metadata"]["qa_suspect_cmd"] = suspects
            import logging
            logging.getLogger("myrag.smart_chunk").warning(
                f"{source} chunk {c['metadata'].get('chunk_index')}: "
                f"possibly broken command token(s) from PDF extraction: {suspects} — review!")
    return merged
