"""PROOF: the Retriever — end-to-end, plus metadata security + routing filters."""
import os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.core.retrieve import Retriever

r = Retriever()

def show(title, hits):
    print(f"\n{title}")
    if not hits:
        print("   (no results)")
        return
    for i, h in enumerate(hits, 1):
        p = h["payload"]
        sc = h.get("rerank_score", h["score"])
        print(f"  {i}. [{p.get('sensitivity'):<12}] {p.get('source','?')[:34]:<34} "
              f"{str(p.get('section'))[:26]:<26} score={sc:.3f}")

# 1) plain end-to-end retrieval
t = time.time()
hits = r.retrieve("how do I clone a disk with dd", top_k=3)
print(f"[end-to-end retrieve in {time.time()-t:.1f}s]")
show("Q: 'how do I clone a disk with dd'  (no filter)", hits)

# 2) SECURITY: microphone doc is 'confidential'. Exclude it → must disappear entirely.
q = "acoustic microphone speed sensor cable"
show(f"Q: {q!r}  (NO filter)", r.retrieve(q, top_k=3))
safe = r.retrieve(q, top_k=3, exclude={"sensitivity": "confidential"})
show(f"Q: {q!r}  (exclude sensitivity=confidential)", safe)
leaked = any(h["payload"].get("sensitivity") == "confidential" for h in safe)
print(f"   → security check: {'❌ LEAK' if leaked else '✅ no confidential chunk returned'}")

# 3) ROUTING: restrict to product = gnm-300
q = "USB communication fault"
routed = r.retrieve(q, top_k=3, where={"product": "gnm-300"})
show(f"Q: {q!r}  (where product=gnm-300)", routed)
offtarget = any(h["payload"].get("product") != "gnm-300" for h in routed)
print(f"   → routing check: {'❌ off-target hit' if offtarget else '✅ all hits are gnm-300'}")

print("\nPROOF_DONE")
