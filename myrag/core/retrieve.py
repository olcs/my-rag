"""
Retriever — the one smart entry point from a question to the best chunks.

Pipeline per query:
  1. embed the query (bge-m3 dense + sparse)
  2. hybrid search in Qdrant → top `candidates` (default 50), with optional metadata
     gating (where / exclude) so security + routing rules apply BEFORE ranking
  3. cross-encoder rerank → keep `top_k` (default 5)
  4. drop anything below `min_score` — if nothing is relevant, return NOTHING rather
     than feed the LLM weak context (this is what prevents confident hallucination)

The models load once and are reused across queries, so only the first call pays warmup.
"""
from __future__ import annotations
import time

from myrag.obs import get_logger
from myrag.core.embeddings import HybridEmbedder
from myrag.core.rerank import Reranker
from myrag.store import QdrantStore, build_filter

log = get_logger("myrag.retrieve")


class Retriever:
    def __init__(self, collection: str = "myrag", use_reranker: bool = True):
        self.emb = HybridEmbedder()
        self.store = QdrantStore(collection=collection)
        self.reranker = Reranker() if use_reranker else None
        log.info(f"retriever ready (rerank={'on' if self.reranker else 'off'})")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidates: int = 50,
        where: dict | None = None,
        exclude: dict | None = None,
        min_score: float = 0.0,
        return_timing: bool = False,
    ) -> list[dict] | tuple[list[dict], dict]:
        """Return up to top_k hits: {id, score, rerank_score?, payload{text, ...}}.

        return_timing=True also returns a {embed_s, search_s, rerank_s} breakdown — used
        by the API to surface per-step latency, without changing the return shape for
        existing callers (scripts, eval harness) that don't ask for it."""
        t0 = time.time()
        qv = self.emb.embed_query(query)
        embed_s = time.time() - t0

        t1 = time.time()
        qfilter = build_filter(where, exclude)
        hits = self.store.search(qv, limit=candidates, prefetch=candidates, query_filter=qfilter)
        search_s = time.time() - t1

        rerank_s = 0.0
        if not hits:
            log.info(f"no candidates for {query!r} (filter too strict?)")
            hits = []
        elif self.reranker:
            t2 = time.time()
            hits = self.reranker.rerank(query, hits, top_k=top_k)
            hits = [h for h in hits if h["rerank_score"] >= min_score]
            rerank_s = time.time() - t2
        else:
            hits = hits[:top_k]

        if return_timing:
            timing = {"embed_s": round(embed_s, 3), "search_s": round(search_s, 3),
                      "rerank_s": round(rerank_s, 3)}
            return hits, timing
        return hits
