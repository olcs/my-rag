"""PROOF: two-stage retrieval. Show top-1 BEFORE rerank vs AFTER for weak queries."""
import os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.core.embeddings import HybridEmbedder
from myrag.core.rerank import Reranker
from myrag.store import QdrantStore

emb = HybridEmbedder()
store = QdrantStore(collection="myrag")
t0 = time.time()
rr = Reranker()
print(f"reranker ready in {time.time()-t0:.1f}s\n", flush=True)

# The two queries where stage-1 hit the right DOC but a weak SECTION last step.
queries = [
    "purpose of the IT strategy policy",
    "robot teach pendant axis keys",
    "what is the emergency stop procedure",
]

def line(h):
    p = h["payload"]
    return f"[{p.get('source','?')[:28]:<28}] {str(p.get('section'))[:34]:<34} :: {p['text'][:70].strip()}"

for q in queries:
    print("=" * 100, flush=True)
    print(f"Q: {q!r}  ... reranking", flush=True)
    qv = emb.embed_query(q)
    stage1 = store.search(qv, limit=20, prefetch=50)   # hybrid funnel: fuse 50 → top 20
    t = time.time()
    stage2 = rr.rerank(q, stage1, top_k=5)             # precise cross-encoder
    dt = time.time() - t

    moved = stage1[0]['id'] != stage2[0]['id']
    print(f"  ({len(stage1)} candidates reranked in {dt*1000:.0f} ms on CPU)", flush=True)
    print(f"  BEFORE (hybrid #1):  {line(stage1[0])}", flush=True)
    print(f"  AFTER  (rerank #1):  {line(stage2[0])}", flush=True)
    print(f"  → top-1 {'CHANGED' if moved else 'unchanged'} | rerank score={stage2[0]['rerank_score']:.3f}", flush=True)
print("\nPROOF_DONE", flush=True)
