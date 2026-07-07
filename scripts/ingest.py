"""
Extraction runner — converts the document catalog into embed-ready chunks.

Usage:
  python scripts/ingest.py                 # all documents
  python scripts/ingest.py policy sames_mic # only catalog keys that match these substrings
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.obs import get_logger
from myrag.ingestion.docling_loader import load_document

log = get_logger("myrag.ingest")
DATA = os.path.join(ROOT, "..", "data")
PROC = os.path.join(ROOT, "data", "processed")

# Each entry = one source document + how it is tagged. This catalog IS the metadata layer.
CATALOG = {
    "itips_manual": {
        "pdf": "i-Tips Manual.pdf",
        "profile": {"vendor": "taikisha", "product": "i-Tips", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "internal"},
    },
    "itips_newfeatures": {
        "pdf": "i-Tips-New Features-V2.pdf",
        "profile": {"vendor": "taikisha", "product": "i-Tips", "doc_type": "release_notes",
                    "department": "engineering", "sensitivity": "internal"},
    },
    "vision_spec": {
        "pdf": "Vision_System_Hardware_Specification_rev (2).pdf",
        "profile": {"vendor": "taikisha", "product": "vision-system", "doc_type": "spec",
                    "department": "engineering", "sensitivity": "internal"},
    },
    "robot_hw": {
        "pdf": "HW0483739_3.pdf",
        "profile": {"vendor": "unknown", "product": "robot-controller", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "internal"},
    },
    "disk_clone_report": {
        "pdf": "Disk_Cloning_Activity_Report_(Ubuntu).pdf",
        "profile": {"vendor": "teipl", "product": "it-ops", "doc_type": "report",
                    "department": "IT", "sensitivity": "internal"},
    },
    "sames_microphone": {
        "pdf": "15.1-SAMES MICROPHONE ( 6190 ) Rev01.PDF",
        "profile": {"vendor": "sames_kremlin", "product": "microphone-6190", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "confidential"},
    },
    "sames_gnm300": {
        "pdf": "8-SAMES GNM 300 USB MODE ( 6449 ).pdf",
        "profile": {"vendor": "sames_kremlin", "product": "gnm-300", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "confidential"},
    },
    "policy_it_strategy": {
        "pdf": "8-Policy for IT Strategy rev VII-TEIPL-IT.pdf",
        "profile": {"vendor": "teipl", "product": "it-strategy", "doc_type": "policy",
                    "department": "IT", "sensitivity": "confidential"},
    },
}


def _audit_folder():
    """Warn about PDFs in data/ that no CATALOG entry references — so an added file is
    never silently skipped. This is where 'I dropped a new PDF' gets surfaced."""
    referenced = {e["pdf"] for e in CATALOG.values()}
    try:
        on_disk = {f for f in os.listdir(DATA) if f.lower().endswith(".pdf")}
    except FileNotFoundError:
        log.warning(f"data folder not found: {DATA}")
        return
    unref = sorted(on_disk - referenced)
    if unref:
        log.warning(f"{len(unref)} PDF(s) in data/ have NO catalog entry (not ingested): {unref}")
        log.warning("  → add them to CATALOG in scripts/ingest.py to include them.")
    missing = sorted(referenced - on_disk)
    if missing:
        log.warning(f"{len(missing)} catalog PDF(s) missing from data/: {missing}")


def main():
    keys = list(CATALOG)
    if len(sys.argv) > 1:
        wanted = sys.argv[1:]
        keys = [k for k in CATALOG if any(w in k for w in wanted)]

    _audit_folder()

    all_stats, failed = [], []
    for key in keys:
        entry = CATALOG[key]
        pdf_path = os.path.join(DATA, entry["pdf"])
        log.info("=" * 64)
        if not os.path.exists(pdf_path):
            log.error(f"[{key}] SKIPPED — file not found: {pdf_path}")
            failed.append((key, "file not found"))
            continue
        try:
            # One document's failure must not abort the whole batch.
            stats = load_document(
                pdf_path=pdf_path,
                out_dir=os.path.join(PROC, key),
                profile=entry["profile"],
            )
            all_stats.append((key, stats))
        except Exception as e:
            log.exception(f"[{key}] FAILED — {type(e).__name__}: {e}")
            failed.append((key, f"{type(e).__name__}: {e}"))

    print("\n" + "=" * 90)
    print(f"{'doc':<20}{'pages':>6}{'chunks':>8}{'tables':>8}{'imgs':>6}"
          f"{'w/tbl':>7}{'w/img':>7}{'medTok':>8}{'maxTok':>8}")
    print("-" * 90)
    for key, s in all_stats:
        print(f"{key:<20}{s['pages']:>6}{s['chunks']:>8}{s['tables']:>8}"
              f"{s['images']:>6}{s['chunks_with_table']:>7}{s['chunks_with_image']:>7}"
              f"{s['median_tokens']:>8}{s['max_tokens']:>8}")

    print("-" * 90)
    print(f"OK: {len(all_stats)}/{len(keys)} documents"
          + (f"  |  FAILED: {len(failed)}" if failed else "  |  no failures"))
    for key, why in failed:
        print(f"  ✗ {key}: {why}")


if __name__ == "__main__":
    main()
