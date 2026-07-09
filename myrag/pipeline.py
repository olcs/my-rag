"""
RagPipeline — the single end-to-end entry point used by BOTH the CLI and the UI.

  ask(query)          → retrieve → rerank → grounded generate, returns a structured
                        result AND appends a full record to logs/queries.jsonl
  add_document(pdf)   → ingest one PDF (Docling → smart chunk) and incrementally index
                        its content chunks into the live collection (no full rebuild)

Every question and every added document is logged (human log + machine-readable JSONL),
so a whole test session — what was added, what was asked, what was retrieved, what was
answered, how long it took — is recoverable and analysable afterwards.
"""
from __future__ import annotations
import json
import os
import re
import time
from datetime import datetime

from myrag.obs import get_logger
from myrag.core.retrieve import Retriever
from myrag.core.generate import Generator, PERSONA_SYSTEM, REFUSAL
from myrag.core import router
from myrag import db, config, tables

log = get_logger("myrag.pipeline")

QUERY_LOG = str(config.QUERY_LOG)
PROC = str(config.PROCESSED_DIR)

# TTL cache: identical question within this window returns the stored answer instantly,
# then "forgets" so a newly added document is reflected within minutes.
CACHE_TTL = config.CACHE_TTL

# Relevance gate: below this, nothing is relevant → refuse WITHOUT calling the LLM. Set LOW
# (0.45) because eval showed hard-but-legit questions (~0.50) overlap the out-of-scope junk
# band; the LLM's grounded prompt is the reliable refuser for that 0.45-0.55 gray zone.
MIN_RELEVANCE = config.MIN_RELEVANCE


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", os.path.splitext(name)[0].lower()).strip("_")[:40]


class RagPipeline:
    def __init__(self, collection: str = "myrag", use_reranker: bool = True):
        self.retriever = Retriever(collection=collection, use_reranker=use_reranker)
        self.generator = Generator()
        db.init_db()
        self._cache: dict = {}                     # key → (result, expiry_ts)
        self.corpus = self._corpus_desc()          # live list of indexed documents
        log.info("pipeline ready")

    def _corpus_desc(self) -> str:
        """Bullet list of indexed documents — fed to the persona so it knows its corpus."""
        try:
            docs = self.retriever.store.distinct_docs()
        except Exception as e:
            log.warning(f"corpus scan failed: {e}")
            docs = {}
        if not docs:
            return "- (no documents indexed yet)"
        return "\n".join(
            f"- {src} — {m.get('product') or '?'} ({m.get('doc_type') or 'doc'})"
            for src, m in sorted(docs.items()))

    # ── query ──────────────────────────────────────────────────────────────────────
    def ask(self, query: str, top_k: int = config.TOP_K, candidates: int = config.CANDIDATES,
            where: dict | None = None, exclude: dict | None = None,
            min_score: float = 0.0, temperature: float = config.TEMPERATURE) -> dict:
        """Blocking ask — drains ask_stream() so both paths share ONE implementation."""
        for ev, data in self.ask_stream(query, top_k=top_k, candidates=candidates,
                                        where=where, exclude=exclude,
                                        min_score=min_score, temperature=temperature):
            if ev == "done":
                return data
        raise RuntimeError("ask_stream ended without a 'done' event")  # unreachable

    def ask_stream(self, query: str, top_k: int = config.TOP_K,
                   candidates: int = config.CANDIDATES,
                   where: dict | None = None, exclude: dict | None = None,
                   min_score: float = 0.0, temperature: float = config.TEMPERATURE):
        """Yield ("meta", dict) after retrieval, ("token", str) while the LLM writes,
        and finally ("done", full_result). Fast paths (route/cache/table/gate) skip
        straight to "done" — they are instant anyway."""
        # 1) route: greetings / meta get an instant persona reply, no retrieval, no 23s.
        intent = router.classify(query)
        if intent != router.DOCUMENT:
            yield "done", self._conversational(query, intent, temperature)
            return

        # 2) TTL cache: identical document question within the window → instant replay.
        key = (query.strip().lower(), repr(where), repr(exclude), min_score)
        now = time.time()
        cached = self._cache.get(key)
        if cached and cached[1] > now:
            res = dict(cached[0])
            res["ts"] = datetime.now().isoformat(timespec="seconds")
            res["cached"] = True
            res["timing"] = {"retrieve_s": 0.0, "generate_s": 0.0, "total_s": 0.0}
            self._append_log(res)
            yield "done", res
            return

        # 3) exact-value fast path: if this is a spec/lookup question that maps to a table
        #    cell, answer it EXACTLY from the structured store — no LLM, no hallucinated
        #    numbers (fixes the measured 44% exact-value weakness of the small model).
        t_tab0 = time.time()
        tab = tables.table_answer(query)
        if tab is not None:
            res = self._table_result(query, tab, round(time.time() - t_tab0, 3))
            self._cache[key] = (res, now + CACHE_TTL)
            self._append_log(res)
            yield "done", res
            return

        t0 = time.time()
        hits, retrieve_timing = self.retriever.retrieve(
            query, top_k=top_k, candidates=candidates,
            where=where, exclude=exclude, min_score=min_score, return_timing=True)
        t_ret = time.time() - t0

        # Relevance gate: nothing relevant → refuse WITHOUT generating (your point exactly).
        top_score = max((float(h.get("rerank_score", h["score"])) for h in hits), default=0.0)
        gated = (not hits) or (top_score < MIN_RELEVANCE)

        # Sources are known the moment retrieval ends — surface them before generation
        # so the UI can show where the answer will come from while tokens stream in.
        yield "meta", {
            "sources": sorted({h["payload"].get("source", "?") for h in hits}),
            "n_hits": len(hits), "gated": gated, "top_score": round(top_score, 3),
            "retrieve_s": round(t_ret, 2),
        }

        t1 = time.time()
        if gated:
            answer = REFUSAL                                     # no LLM call at all
            yield "token", answer
        else:
            parts: list[str] = []
            for tok in self.generator.answer_stream(query, hits, temperature=temperature):
                parts.append(tok)
                yield "token", tok
            answer = "".join(parts).strip()
        t_gen = time.time() - t1

        result = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "query": query,
            "answer": answer,
            "sources": sorted({h["payload"].get("source", "?") for h in hits}),
            "n_hits": len(hits),
            "hits": [{
                "id": h["id"],
                "source": h["payload"].get("source"),
                "section": h["payload"].get("section"),
                "sensitivity": h["payload"].get("sensitivity"),
                "score": round(float(h.get("rerank_score", h["score"])), 4),
                "text": h["payload"]["text"],
            } for h in hits],
            "timing": {**retrieve_timing, "retrieve_s": round(t_ret, 2),
                       "generate_s": round(t_gen, 2), "total_s": round(t_ret + t_gen, 2)},
            "model": self.generator.model,
            "temperature": temperature,
            "intent": "document",
            "cached": False,
            "gated": gated,
            "top_score": round(top_score, 3),
            "filters": {"where": where, "exclude": exclude, "min_score": min_score},
        }
        if not gated:                              # don't cache a "not found" refusal
            self._cache[key] = (result, now + CACHE_TTL)
        self._append_log(result)
        yield "done", result

    def _table_result(self, query: str, tab: dict, took_s: float) -> dict:
        """Wrap a structured table hit in the standard result schema (as if a hit)."""
        result = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "query": query,
            "answer": tab["text"],
            "sources": [tab["doc"]],
            "n_hits": len(tab["cells"]),
            "hits": [{
                "id": None, "source": tab["doc"],
                "section": f'table · {tab["entity"]} × {c["col_header"]}',
                "sensitivity": None, "score": 1.0, "text": c["value"],
            } for c in tab["cells"]],
            "timing": {"retrieve_s": took_s, "generate_s": 0.0, "total_s": took_s},
            "model": "table-store", "temperature": 0.0,
            "intent": "document", "cached": False, "gated": False,
            "top_score": 1.0, "table_lookup": True,
            "table": {"entity": tab["entity"], "attribute": tab["attribute"]},
            "filters": {"where": None, "exclude": None, "min_score": 0.0},
        }
        return result

    def _conversational(self, query: str, intent: str, temperature: float) -> dict:
        """Greeting / meta → persona reply, no retrieval. Fast and corpus-aware."""
        t = time.time()
        system = PERSONA_SYSTEM.format(corpus=self.corpus)
        answer = self.generator.chat(query, system, temperature=max(temperature, 0.2))
        result = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "query": query, "answer": answer, "sources": [], "n_hits": 0, "hits": [],
            "timing": {"retrieve_s": 0.0, "generate_s": round(time.time() - t, 2),
                       "total_s": round(time.time() - t, 2)},
            "model": self.generator.model, "temperature": temperature,
            "intent": intent, "cached": False,
            "filters": {"where": None, "exclude": None, "min_score": 0.0},
        }
        self._append_log(result)
        return result

    # ── ingest one document live ─────────────────────────────────────────────────────
    def add_document(self, pdf_path: str, profile: dict, key: str | None = None) -> dict:
        from myrag.ingestion.docling_loader import load_document, file_sha256

        name = os.path.basename(pdf_path)
        # Dedup by CONTENT hash (not filename) BEFORE the slow extraction: if this exact
        # document is already indexed, discard it — no re-processing, no duplicate chunks.
        doc_sha = file_sha256(pdf_path)
        if self.retriever.store.doc_sha_exists(doc_sha):
            log.info(f"add_document: DUPLICATE {name} (sha {doc_sha}) — discarded, not indexed")
            rec = {"ts": datetime.now().isoformat(timespec="seconds"), "event": "add_document",
                   "source": name, "doc_sha": doc_sha, "skipped": "duplicate",
                   "indexed_chunks": 0, "total_points": self.retriever.store.count()}
            self._append_log(rec)
            return rec

        key = key or _slug(name)
        out_dir = os.path.join(PROC, key)
        log.info(f"add_document: {name} → key={key} (sha {doc_sha})")
        stats = load_document(pdf_path=pdf_path, out_dir=out_dir, profile=profile)

        chunks = [c for c in json.load(open(os.path.join(out_dir, "chunks.json")))
                  if c["metadata"].get("embed")]
        vectors = self.retriever.emb.embed([c["text"] for c in chunks])
        self.retriever.store.ensure_collection()          # no recreate → incremental
        self.retriever.store.upsert(chunks, vectors)

        self._cache.clear()                # new doc may change answers → drop stale cache
        self.corpus = self._corpus_desc()  # persona now knows the new document
        try:                               # its tables become exact-lookup-able too
            tables.build_table_store()
        except Exception as e:
            log.warning(f"table store rebuild skipped: {e}")

        rec = {"ts": datetime.now().isoformat(timespec="seconds"), "event": "add_document",
               "key": key, "source": os.path.basename(pdf_path), "profile": profile,
               "indexed_chunks": len(chunks), "total_points": self.retriever.store.count()}
        self._append_log(rec)
        log.info(f"add_document done: +{len(chunks)} chunks | collection now {rec['total_points']}")
        return rec

    def _append_log(self, record: dict):
        if "query" in record:
            log.info(f"Q: {record['query']!r} | {record['n_hits']} hits | "
                     f"{record['timing']['total_s']}s | sources={record['sources']}")
            record["db_id"] = db.log_query(record)   # → SQLite (analysis DB); id → feedback later
        os.makedirs(os.path.dirname(QUERY_LOG), exist_ok=True)
        with open(QUERY_LOG, "a", encoding="utf-8") as f:  # → JSONL (raw backup)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
