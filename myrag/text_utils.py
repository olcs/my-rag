"""Conservative text normalization for extracted chunks.

We only apply SAFE fixes — ones that can't corrupt technical content (part numbers,
codes, units, shell commands). We deliberately do NOT try to split glued words like
"64GB" -> "64 GB" (that would wreck "GigE", "IP66", "GenICam"): recovering spaces the
PDF never encoded is a job for OCR/vision, not string surgery.

Two hard rules learned from the corpus:
  * Fenced code blocks (``` ... ```) are kept VERBATIM — never reflow whitespace or
    indentation inside them (a mangled command/code line is worse than ugly prose).
  * We do NOT insert a space after commas. "conv=noerror,sync" is a real shell flag,
    not prose with a missing space; auto-spacing it corrupts commands and CSV-like data.
"""
from __future__ import annotations
import re
import unicodedata

_SOFT_HYPHEN = "­"
_WS = re.compile(r"[ \t\f\v]+")
_MULTI_NL = re.compile(r"\n{3,}")
_SPACE_NL = re.compile(r"[ \t]*\n[ \t]*")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")           # dehyphenate word broken across lines
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")    # "word ," -> "word,"
_FENCE = re.compile(r"(```.*?```)", re.DOTALL)        # fenced code — protected verbatim


def _norm_prose(s: str) -> str:
    """Whitespace/typography fixes for PROSE only (never applied inside code fences)."""
    s = unicodedata.normalize("NFKC", s)     # canonical unicode (fi ligatures, etc.)
    s = s.replace(_SOFT_HYPHEN, "").replace("\r", "")
    s = _HYPHEN_BREAK.sub(r"\1\2", s)        # "config-\nuration" -> "configuration"
    s = _SPACE_BEFORE_PUNCT.sub(r"\1", s)    # strip space before punctuation
    s = _WS.sub(" ", s)                      # collapse runs of spaces/tabs
    s = _SPACE_NL.sub("\n", s)               # trim spaces around newlines
    s = _MULTI_NL.sub("\n\n", s)             # collapse >2 blank lines
    return s


def normalize_text(s: str | None) -> str:
    if not s:
        return ""
    # Split on fenced code so prose fixes never touch a command/code block.
    parts = _FENCE.split(s)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:                       # inside ``` ... ``` → keep verbatim
            out.append(part.replace("\r", ""))
        else:
            out.append(_norm_prose(part))
    return "".join(out).strip()
