
"""PROOF: router (greeting/meta/document) + persona + TTL cache."""
import os, sys, time
os.environ.setdefault("RERANK_DEVICE", "cpu")
os.environ.setdefault("RERANK_MAX_LEN", "256")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.pipeline import RagPipeline

p = RagPipeline()
print("\nCORPUS the persona knows:\n" + p.corpus + "\n", flush=True)

def show(q):
    t = time.time()
    r = p.ask(q)
    print("=" * 90, flush=True)
    print(f"Q: {q!r}", flush=True)
    print(f"   intent={r.get('intent')}  cached={r.get('cached')}  total={time.time()-t:.1f}s", flush=True)
    print(f"   A: {r['answer'][:220]}", flush=True)

show("hi")                                            # greeting → instant persona
show("who are you and what documents do you have?")   # meta → lists corpus
show("what command clones the disk?")                 # document → RAG (slow)
show("what command clones the disk?")                 # SAME → cached (instant)
print("\nPROOF_DONE", flush=True)
