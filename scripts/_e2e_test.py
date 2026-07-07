"""End-to-end test — drives the SAME RagPipeline the UI calls. Must all pass before handover."""
import os, sys, time
os.environ.setdefault("RERANK_DEVICE", "cpu")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.pipeline import RagPipeline, QUERY_LOG
from myrag.core.generate import REFUSAL

checks = []
def check(name, ok, detail=""):
    checks.append(ok)
    print(f"{'✅' if ok else '❌'} {name} — {detail}", flush=True)

t0 = time.time()
pipe = RagPipeline()
print(f"[pipeline loaded in {time.time()-t0:.1f}s]\n", flush=True)

# --- ASK path (what the 'Ask' tab calls) ---
r = pipe.ask("what command clones the disk?", candidates=10)
check("grounded answer (disk clone)",
      "dd" in r["answer"] and any("Disk_Clon" in s for s in r["sources"]),
      f"src={r['sources']} | {r['answer'][:60]!r}")

r = pipe.ask("microphone acoustic sensor cable 1 metre part number", candidates=10)
check("exact-number answer (part no)",
      any(c.isdigit() for c in r["answer"]) and "MICROPHONE" in " ".join(r["sources"]).upper(),
      f"{r['answer'][:60]!r}")

r = pipe.ask("recommended oil change interval for a diesel generator?", candidates=10)
check("refusal on out-of-corpus (no hallucination)",
      REFUSAL.lower() in r["answer"].lower(), f"{r['answer'][:60]!r}")

# --- security filter through the pipeline ---
r = pipe.ask("microphone sensor cable", candidates=10, exclude={"sensitivity": "confidential"})
check("security exclude (no confidential leak)",
      not any(h["sensitivity"] == "confidential" for h in r["hits"]),
      f"{len(r['hits'])} hits, sensitivities={sorted({h['sensitivity'] for h in r['hits']})}")

# --- ADD DOCUMENTS path (what the 'Add documents' tab calls) ---
before = pipe.retriever.store.count()
rec = pipe.add_document(
    os.path.join(ROOT, "..", "data", "Vision_System_Hardware_Specification_rev (2).pdf"),
    {"vendor": "e2e", "product": "vision", "doc_type": "spec",
     "department": "engineering", "sensitivity": "internal"},
    key="e2e_test_doc")
after = pipe.retriever.store.count()
check("add_document ingests + indexes live",
      rec["indexed_chunks"] > 0 and after >= before, f"+{rec['indexed_chunks']} chunks, {before}->{after}")

# --- logging ---
n = len(open(QUERY_LOG).read().strip().splitlines())
check("queries.jsonl logging", n >= 5, f"{n} records")

print(f"\n{sum(checks)}/{len(checks)} checks passed", flush=True)
print("E2E_PASS" if all(checks) else "E2E_FAIL", flush=True)
