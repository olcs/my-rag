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
    ) -> list[dict]:
        """Return up to top_k hits: {id, score, rerank_score?, payload{text, ...}}."""
        qv = self.emb.embed_query(query)
        qfilter = build_filter(where, exclude)
        hits = self.store.search(qv, limit=candidates, prefetch=candidates, query_filter=qfilter)

        if not hits:
            log.info(f"no candidates for {query!r} (filter too strict?)")
            return []

        if self.reranker:
            hits = self.reranker.rerank(query, hits, top_k=top_k)
            hits = [h for h in hits if h["rerank_score"] >= min_score]
        else:
            hits = hits[:top_k]

        return hits
