"""
Index every processed document into the Qdrant `myrag` collection.

Only chunks flagged metadata.embed == True are vectorised — toc/index/boilerplate
are skipped (they stay in chunks.json, just out of the search index). Each point
carries its full metadata payload so retrieval can filter, route, and cite.

Usage:
  python scripts/index.py            # (re)build the whole index
"""
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.obs import get_logger
from myrag.core.embeddings import HybridEmbedder
from myrag.store import QdrantStore
from myrag import tables

log = get_logger("myrag.index")
PROC = os.path.join(ROOT, "data", "processed")


def load_content_chunks() -> list[dict]:
    """All embeddable content chunks across every processed doc."""
    chunks = []
    for f in sorted(glob.glob(os.path.join(PROC, "*", "chunks.json"))):
        doc = json.load(open(f))
        keep = [c for c in doc if c["metadata"].get("embed")]
        skip = len(doc) - len(keep)
        log.info(f"{os.path.basename(os.path.dirname(f)):<20} {len(keep):>3} content "
                 f"(+{skip} skipped noise)")
        chunks.extend(keep)
    return chunks


def main():
    chunks = load_content_chunks()
    log.info(f"total embeddable chunks: {len(chunks)}")

    t0 = time.time()
    emb = HybridEmbedder()
    vectors = emb.embed([c["text"] for c in chunks])
    log.info(f"embedded {len(vectors)} chunks in {time.time()-t0:.1f}s | sparse={emb.supports_sparse}")

    store = QdrantStore(collection="myrag").ensure_collection(recreate=True)
    store.upsert(chunks, vectors)
    log.info(f"index built: {store.count()} points in 'myrag'")

    # Build the structured table store too — the exact-value fast path (Text-to-SQL) reads
    # from it, so it must be rebuilt whenever the corpus is re-indexed.
    n_cells = tables.build_table_store()
    log.info(f"table store built: {n_cells} cells → {tables.TABLES_DB}")

    # ── PROOF: cross-document routing. Each query should surface the RIGHT manual. ──
    trials = [
        ("GNM 300 USB communication fault",        "8-SAMES GNM 300 USB MODE ( 6449 ).pdf"),
        ("acoustic microphone speed sensor cable", "15.1-SAMES MICROPHONE ( 6190 ) Rev01.PDF"),
        ("clone a disk using the dd command",      "Disk_Cloning_Activity_Report_(Ubuntu).pdf"),
        ("purpose of the IT strategy policy",      "8-Policy for IT Strategy rev VII-TEIPL-IT.pdf"),
        ("robot teach pendant axis keys",          "HW0483739_3.pdf"),
    ]
    print("\n" + "=" * 78)
    print("CROSS-DOCUMENT ROUTING PROOF (top hit's source must match expected doc)")
    print("=" * 78)
    passed = 0
    for query, expected in trials:
        hits = store.search(emb.embed_query(query), limit=3)
        top = hits[0]["payload"]
        ok = top["source"] == expected
        passed += ok
        print(f"\nQ: {query!r}")
        print(f"   → {'✅' if ok else '❌'} {top['source']}  [{top.get('product')}]  score={hits[0]['score']:.3f}")
        print(f"     section: {top.get('section')}")
    print(f"\n{passed}/{len(trials)} queries routed to the correct document")
    print("PROOF_DONE")


if __name__ == "__main__":
    main()
