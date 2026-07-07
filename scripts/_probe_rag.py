"""PROOF: full RAG. Retriever -> Generator. Grounded answers + refusal on out-of-corpus."""
import os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.core.retrieve import Retriever
from myrag.core.generate import Generator, REFUSAL

r = Retriever()
g = Generator()

def ask(query, **kw):
    # candidates kept modest: on the 8GB laptop the reranker runs on CPU (RERANK_DEVICE=cpu),
    # so fewer candidates keeps latency sane. The A4000 deployment uses GPU + more candidates.
    hits = r.retrieve(query, top_k=5, candidates=12, **kw)
    t = time.time()
    ans = g.answer(query, hits)
    print("=" * 90)
    print(f"Q: {query}")
    srcs = sorted({h['payload'].get('source','?') for h in hits})
    print(f"   [retrieved {len(hits)} chunks from: {', '.join(s[:30] for s in srcs) or 'none'}]")
    print(f"   [answered in {time.time()-t:.1f}s]")
    print(f"\nA: {ans}\n")
    return ans

# 1) grounded + EXACT number: the microphone cable part numbers live in sames_microphone
ask("What is the part number for the 1 metre microphone acoustic sensor cable?")

# 2) grounded procedure
ask("What command is used to clone the disk, and how do I verify disk model information?")

# 3) ZERO-HALLUCINATION: not in the corpus at all. Must REFUSE, not invent.
a3 = ask("What is the recommended engine oil change interval for a diesel generator?")
print(f"   → refusal check: {'✅ refused (no hallucination)' if REFUSAL.lower() in a3.lower() else '❌ did NOT refuse — HALLUCINATION RISK'}")

print("\nPROOF_DONE")
