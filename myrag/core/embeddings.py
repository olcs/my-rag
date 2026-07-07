"""
Hybrid embedder — bge-m3 (dense 1024d + sparse lexical) with a dense-only fallback.

Why hybrid: dense vectors find things by MEANING; sparse (lexical) vectors find things
by EXACT TERM — alarm codes (SRVO-023), part numbers (GNM 300), specs (RTX A4000).
bge-m3 produces both from one model. If bge-m3 can't load, we fall back to
bge-large-en-v1.5 (also 1024d, so the Qdrant collection dimension never changes) —
dense only, sparse disabled.

Device: uses cuda:0 when available (must be passed explicitly — FlagEmbedding does NOT
auto-place on GPU), else CPU.
"""
from __future__ import annotations
import torch

from myrag.obs import get_logger
from myrag import config

log = get_logger("myrag.embed")

PRIMARY_MODEL = config.EMBED_MODEL
FALLBACK_MODEL = config.EMBED_FALLBACK
DIM = config.EMBED_DIM


def _device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _to_sparse(lexical_weights: dict) -> dict:
    """FlagEmbedding {token_id: weight} → Qdrant sparse {indices, values}."""
    return {
        "indices": [int(k) for k in lexical_weights.keys()],
        "values": [float(v) for v in lexical_weights.values()],
    }


class HybridEmbedder:
    def __init__(self):
        self.dim = DIM
        self.supports_sparse = False
        self._model = None
        self._kind = None
        self._load()

    def _load(self):
        dev = _device()
        try:
            from FlagEmbedding import BGEM3FlagModel
            self._model = BGEM3FlagModel(PRIMARY_MODEL, use_fp16=(dev != "cpu"), devices=dev)
            self._kind = "bge-m3"
            self.supports_sparse = True
            log.info(f"embedder: {PRIMARY_MODEL} on {dev} (dense+sparse)")
        except Exception as e:
            log.warning(f"bge-m3 load failed ({e}); falling back to {FALLBACK_MODEL} (dense only)")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(FALLBACK_MODEL, device=dev)
            self._kind = "fallback"
            self.supports_sparse = False
            log.info(f"embedder: {FALLBACK_MODEL} on {dev} (dense only)")

    def embed(self, texts: list[str], batch_size: int = 12) -> list[dict]:
        """Return [{dense: [1024 floats], sparse: {indices, values} | None}] per text."""
        if self._kind == "bge-m3":
            out = self._model.encode(
                texts, batch_size=batch_size,
                return_dense=True, return_sparse=True, return_colbert_vecs=False,
            )
            dense = out["dense_vecs"]
            sparse = out["lexical_weights"]
            return [
                {"dense": dense[i].tolist(), "sparse": _to_sparse(sparse[i])}
                for i in range(len(texts))
            ]
        # fallback: dense only
        dense = self._model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
        return [{"dense": dense[i].tolist(), "sparse": None} for i in range(len(texts))]

    def embed_query(self, text: str) -> dict:
        return self.embed([text])[0]
