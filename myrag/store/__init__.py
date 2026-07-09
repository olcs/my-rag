"""
Qdrant vector store — local, on-disk, hybrid (dense + sparse).

One collection with TWO named vectors per point:
  * "dense"  — 1024d semantic vector (cosine)   → finds by MEANING
  * "sparse" — lexical term weights             → finds by EXACT TERM (part #s, codes)

Search fuses both with Reciprocal Rank Fusion (RRF) via Qdrant's Query API, so a
query for "GNM 300 cable" is matched both semantically and on the literal tokens.

If the embedder has no sparse support (bge-large fallback), the collection is still
created with the sparse slot but search degrades gracefully to dense-only.
"""
from __future__ import annotations
import os

from qdrant_client import QdrantClient, models

from myrag.obs import get_logger

log = get_logger("myrag.store")

from myrag import config

DENSE_DIM = config.EMBED_DIM


def build_filter(where: dict | None = None, exclude: dict | None = None):
    """Turn plain dicts into a Qdrant Filter.

    where={"product": "gnm-300"}                → must match (routing)
    exclude={"sensitivity": "confidential"}     → must NOT match (security)
    List values mean "any of": where={"department": ["IT", "engineering"]}.
    """
    def _cond(k, v):
        if isinstance(v, (list, tuple, set)):
            return models.FieldCondition(key=k, match=models.MatchAny(any=list(v)))
        return models.FieldCondition(key=k, match=models.MatchValue(value=v))

    must = [_cond(k, v) for k, v in (where or {}).items()]
    must_not = [_cond(k, v) for k, v in (exclude or {}).items()]
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


class QdrantStore:
    def __init__(self, collection: str | None = None, path: str | None = None):
        self.collection = collection or config.QDRANT_COLLECTION
        # QDRANT_URL set → connect to the Qdrant SERVER (REST API + dashboard, concurrent
        # access). Unset → embedded on-disk mode (single process). Same code either way.
        if config.QDRANT_URL:
            self.client = QdrantClient(url=config.QDRANT_URL)
            log.info(f"qdrant: server {config.QDRANT_URL} | collection={self.collection!r}")
        else:
            path = path or str(config.QDRANT_PATH)
            os.makedirs(path, exist_ok=True)
            self.client = QdrantClient(path=path)
            log.info(f"qdrant: local store at {path} | collection={self.collection!r}")

    def ensure_collection(self, recreate: bool = False):
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE),
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(),
                },
            )
            log.info(f"qdrant: created collection {self.collection!r} (dense {DENSE_DIM}d + sparse)")
        return self

    def upsert(self, chunks: list[dict], vectors: list[dict], batch_size: int = 64):
        """chunks: [{id, text, metadata, ...}]  vectors: [{dense, sparse|None}] (aligned)."""
        assert len(chunks) == len(vectors), "chunks/vectors length mismatch"
        points = []
        for chunk, vec in zip(chunks, vectors):
            named = {"dense": vec["dense"]}
            if vec.get("sparse"):
                named["sparse"] = models.SparseVector(
                    indices=vec["sparse"]["indices"], values=vec["sparse"]["values"]
                )
            payload = {"text": chunk["text"], **chunk.get("metadata", {})}
            points.append(models.PointStruct(id=chunk["id"], vector=named, payload=payload))

        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i : i + batch_size])
        log.info(f"qdrant: upserted {len(points)} points into {self.collection!r}")
        return len(points)

    def search(self, query_vec: dict, limit: int = 5, prefetch: int = 50,
               query_filter=None) -> list[dict]:
        """Hybrid RRF search. query_vec = {dense, sparse|None} from embed_query().

        query_filter (from build_filter) is applied to EACH retrieval branch, so the
        metadata rules gate candidates before fusion — a filtered-out chunk can never
        surface, whatever its vector score.
        """
        has_sparse = bool(query_vec.get("sparse"))
        if has_sparse:
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=query_vec["dense"], using="dense",
                                    limit=prefetch, filter=query_filter),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=query_vec["sparse"]["indices"],
                            values=query_vec["sparse"]["values"],
                        ),
                        using="sparse",
                        limit=prefetch,
                        filter=query_filter,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            res = self.client.query_points(
                self.collection, query=query_vec["dense"], using="dense",
                limit=limit, with_payload=True, query_filter=query_filter,
            )
        return [
            {"id": p.id, "score": p.score, "payload": p.payload}
            for p in res.points
        ]

    def count(self) -> int:
        return self.client.count(self.collection).count

    def doc_sha_exists(self, doc_sha: str) -> bool:
        """True if any indexed chunk already has this content hash (duplicate document)."""
        if not self.client.collection_exists(self.collection):
            return False
        flt = build_filter(where={"doc_sha": doc_sha})
        return self.client.count(self.collection, count_filter=flt, exact=True).count > 0

    def distinct_docs(self) -> dict:
        """{source: {product, doc_type, vendor, category}} for every indexed document —
        powers the assistant's live knowledge of what corpus it can answer about, and the
        UI's category-scoped document listing."""
        docs: dict = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset,
                with_payload=True, with_vectors=False)
            for p in points:
                pl = p.payload or {}
                src = pl.get("source")
                if src and src not in docs:
                    docs[src] = {"product": pl.get("product"), "doc_type": pl.get("doc_type"),
                                 "vendor": pl.get("vendor"), "category": pl.get("category")}
            if offset is None:
                break
        return docs
