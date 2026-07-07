"""PROOF: index one real doc's chunks into Qdrant and run a hybrid query."""
import json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.core.embeddings import HybridEmbedder
from myrag.store import QdrantStore

CHUNKS = os.path.join(ROOT, "data", "processed", "sames_microphone", "chunks.json")

chunks = json.load(open(CHUNKS))
print(f"loaded {len(chunks)} chunks from sames_microphone", flush=True)

t0 = time.time()
emb = HybridEmbedder()
print(f"embedder ready in {time.time()-t0:.1f}s | sparse={emb.supports_sparse}", flush=True)

vectors = emb.embed([c["text"] for c in chunks])
print(f"embedded {len(vectors)} chunks", flush=True)

store = QdrantStore(collection="probe_microphone").ensure_collection(recreate=True)
n = store.upsert(chunks, vectors)
print(f"indexed {n} points | collection count = {store.count()}", flush=True)

query = "microphone sensor cable connection"
print(f"\nQUERY: {query!r}\n" + "-" * 70, flush=True)
hits = store.search(emb.embed_query(query), limit=3)
for rank, h in enumerate(hits, 1):
    text = h["payload"]["text"].replace("\n", " ")[:160]
    section = h["payload"].get("section", "?")
    print(f"#{rank}  score={h['score']:.4f}  [{section}]", flush=True)
    print(f"     {text}", flush=True)
print("\nPROOF_DONE", flush=True)
