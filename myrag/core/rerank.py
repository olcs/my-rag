"""
Cross-encoder reranker — bge-reranker-v2-m3.

Why a second stage: the Qdrant hybrid search scores each chunk INDEPENDENTLY of the
query text (dense cosine + sparse overlap). It's a great, fast filter but it can't read
query and passage TOGETHER, so it often puts the right document first yet not the best
chunk. A cross-encoder feeds [query, passage] through one transformer and scores their
actual relevance — far more precise, but too slow to run on the whole corpus. So we use
the classic funnel: hybrid-retrieve ~50 candidates cheaply, then rerank only those.

Device (measured on this corpus, 20 candidates @ max_length 512):
  * GPU  → ~2.4s / query, full quality, +2.3 GB VRAM.
  * CPU  → ~31-67s / query (too slow for interactive use).
The deployment target (RTX A4000 16 GB) has ample room for reranker + LLM together, so
we default to GPU. Set RERANK_DEVICE=cpu to force CPU on a VRAM-constrained box (e.g.
the 8 GB dev laptop once the LLM is co-resident).

Backend note: sentence-transformers CrossEncoder, not FlagEmbedding's FlagReranker —
the latter's tokenizer path calls transformers' removed `prepare_for_model` and crashes
on the installed stack. CrossEncoder runs the same weights cleanly.
"""
from __future__ import annotations
import math
import os

from myrag.obs import get_logger
from myrag import config

log = get_logger("myrag.rerank")

MODEL = config.RERANK_MODEL


def _default_device() -> str:
    if config.RERANK_DEVICE:
        return config.RERANK_DEVICE
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class Reranker:
    def __init__(self, model: str = MODEL, device: str | None = None, max_length: int | None = None):
        from sentence_transformers import CrossEncoder
        self.device = device or _default_device()
        # Shorter max_length = faster CPU reranking. Env-tunable (laptop sets 256, the
        # A4000 keeps 512 since GPU is fast either way). Full chunk text is still returned
        # to the LLM regardless — truncation only affects the relevance score.
        if max_length is None:
            max_length = config.RERANK_MAX_LEN
        self._m = CrossEncoder(model, device=self.device, max_length=max_length)
        log.info(f"reranker: {model} on {self.device} (max_length={max_length})")

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """candidates: [{id, score, payload:{text,...}}] from QdrantStore.search().

        Returns the top_k re-scored candidates (adds 'rerank_score' in 0..1), best first.
        """
        if not candidates:
            return []
        pairs = [[query, c["payload"]["text"]] for c in candidates]
        scores = self._m.predict(pairs)   # raw relevance logits, one per pair
        for c, s in zip(candidates, scores):
            c["rerank_score"] = 1.0 / (1.0 + math.exp(-float(s)))  # sigmoid → readable 0..1
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_k]
