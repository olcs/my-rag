"""
Query router — decide, cheaply, what KIND of input this is before spending 23s on RAG.

  greeting → "hi", "thanks", "good morning"        → instant persona reply, no retrieval
  meta     → "who are you", "what documents..."     → persona reply that lists the corpus
  document → everything substantive                 → full retrieve → rerank → grounded LLM

It is rule-based on purpose: fast, deterministic, and it DEFAULTS to `document`, so a real
question can never be misrouted into small talk (the worst case is a rare chit-chat line
falling through to RAG, which simply refuses — safe). We do not try to detect general-
knowledge "out of scope" here; the grounded prompt already refuses those.
"""
from __future__ import annotations
import re

GREETING = "greeting"
META = "meta"
DOCUMENT = "document"

# Whole-input pleasantries (must match the ENTIRE query so "hi, how do I clone a disk"
# is NOT treated as a greeting).
_GREETING = re.compile(
    r"^\s*(hi+|hey+|hello+|yo|hiya|hola|namaste|greetings|sup|howdy|"
    r"good\s+(morning|afternoon|evening|day)|"
    r"thanks?|thank\s*you|thx|ty|okay?|k|cool|great|nice|awesome|perfect|"
    r"bye|goodbye|see\s*you|good\s*night)"
    r"(\s+(bro|man|dude|buddy|mate|pal|sir|ma'?am|guys?|there|all|everyone|friend|team))*"
    r"[\s!.,]*$", re.I)

# Small talk — searched ANYWHERE in the query. These phrases essentially never appear in a
# real manual question, so matching them (even with a greeting prefix like "hey bro …" or a
# typo like "oyu") safely routes to the conversational path instead of a 23s RAG lookup.
_SMALLTALK = re.compile(
    r"\bhow\s+(are|r|'?re)\s+(you|u|ya|yah|yaa|oyu|yu|things)\b"
    r"|\bhow\s+(you|u|ya)\s+(doin|doing)\b"
    r"|\bhow('?s| is)\s+(it\s+going|things|life|everything|your\s+day)\b"
    r"|\b(what'?s|whats|wat'?s|was+|wa+z+)\s*up\b"
    r"|\bhow\s+do\s+you\s+do\b"
    r"|\bhow\s+have\s+you\s+been\b"
    r"|\b(nice|good|pleasure)\s+to\s+(meet|see)\s+(you|u|ya)\b"
    r"|\b(you|u)\s+(good|ok|okay|alright|there)\b"
    r"|\blong\s+time\s+no\s+see\b",
    re.I)

# Questions about the assistant / corpus itself (not about the manuals' content).
_META = [
    re.compile(r"\b(who|what)\s+(are|r)\s+(you|u|this)\b", re.I),
    re.compile(r"\bwhat('?s| is)\s+(this|your\s+purpose)\b", re.I),
    re.compile(r"\bwhat\s+(can|do)\s+(you|u)\s+(do|help|offer|answer)", re.I),
    re.compile(r"\bhow\s+(can|do)\s+(you|u)\s+help", re.I),
    re.compile(r"\bwhat\s+(documents?|docs?|manuals?|files?|pdfs?|data|topics?)\b", re.I),
    re.compile(r"\bwhich\s+(documents?|docs?|manuals?|files?)\b", re.I),
    re.compile(r"\bwhat\s+(do|can)\s+(you|u)\s+know\b", re.I),
    re.compile(r"\b(your|ur)\s+name\b", re.I),
    re.compile(r"\bwhat\s+can\s+i\s+ask\b", re.I),
]


def classify(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return GREETING
    if _GREETING.match(q) or _SMALLTALK.search(q):
        return GREETING
    for rx in _META:
        if rx.search(q):
            return META
    return DOCUMENT
