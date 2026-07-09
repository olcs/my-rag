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
DATA = os.path.join(ROOT, "data")
PROC = os.path.join(ROOT, "data", "processed")

# Each entry = one source document + how it is tagged. This catalog IS the metadata layer.
# `category` powers the UI's department-style browsing/filtering (robot/equipment manuals
# vs. the i-Tips software suite vs. general IT/policy docs) — it's just another payload
# field, filterable via RagPipeline.ask(where={"category": ...}) like any other tag.
CATALOG = {
    "itips_manual": {
        "pdf": "i-Tips Manual.pdf",
        "profile": {"vendor": "taikisha", "product": "i-Tips", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "internal", "category": "itips"},
    },
    "itips_newfeatures": {
        "pdf": "i-Tips-New Features-V2.pdf",
        "profile": {"vendor": "taikisha", "product": "i-Tips", "doc_type": "release_notes",
                    "department": "engineering", "sensitivity": "internal", "category": "itips"},
    },
    "vision_spec": {
        "pdf": "Vision_System_Hardware_Specification_rev (2).pdf",
        "profile": {"vendor": "taikisha", "product": "vision-system", "doc_type": "spec",
                    "department": "engineering", "sensitivity": "internal", "category": "itips"},
    },
    "robot_hw": {
        "pdf": "HW0483739_3.pdf",
        "profile": {"vendor": "unknown", "product": "robot-controller", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "internal", "category": "robot"},
    },
    "disk_clone_report": {
        "pdf": "Disk_Cloning_Activity_Report_(Ubuntu).pdf",
        "profile": {"vendor": "teipl", "product": "it-ops", "doc_type": "report",
                    "department": "IT", "sensitivity": "internal", "category": "it_general"},
    },
    "sames_microphone": {
        "pdf": "15.1-SAMES MICROPHONE ( 6190 ) Rev01.PDF",
        "profile": {"vendor": "sames_kremlin", "product": "microphone-6190", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "confidential", "category": "robot"},
    },
    "sames_gnm300": {
        "pdf": "8-SAMES GNM 300 USB MODE ( 6449 ).pdf",
        "profile": {"vendor": "sames_kremlin", "product": "gnm-300", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "confidential", "category": "robot"},
    },
    "policy_it_strategy": {
        "pdf": "8-Policy for IT Strategy rev VII-TEIPL-IT.pdf",
        "profile": {"vendor": "teipl", "product": "it-strategy", "doc_type": "policy",
                    "department": "IT", "sensitivity": "confidential", "category": "it_general"},
    },
    "disk_mount_and_db_sync": {
        "pdf": "Disk Mount and DB Sync.pdf",
        "profile": {"vendor": "teipl", "product": "it-ops", "doc_type": "report",
                    "department": "IT", "sensitivity": "internal", "category": "it_general"},
    },
    "production_server_setup_v2": {
        "pdf": "Production_Server_Setup_v2.pdf",
        "profile": {"vendor": "teipl", "product": "it-ops", "doc_type": "setup_guide",
                    "department": "IT", "sensitivity": "internal", "category": "it_general"},
    },
    "i_tips_guide_v3": {
        "pdf": "i-Tips Guide v3 .pdf",
        "profile": {"vendor": "taikisha", "product": "i-Tips", "doc_type": "guide",
                    "department": "engineering", "sensitivity": "internal", "category": "itips"},
    },
    "user_error_tei_support_backend": {
        "pdf": "user-error-tei-support-backend.pdf",
        "profile": {"vendor": "teipl", "product": "support-backend", "doc_type": "error_reference",
                    "department": "IT", "sensitivity": "internal", "category": "it_general"},
    },
    "vse_vhm_en_0517_1": {
        "pdf": "vse_vhm_en_0517 (1).pdf",
        "profile": {"vendor": "vse_volumentechnik", "product": "vhm", "doc_type": "manual",
                    "department": "engineering", "sensitivity": "internal", "category": "robot"},
    },
}


# Vendor / doc-type keyword hints for auto-tagging PDFs that have no explicit CATALOG
# entry. Add an explicit CATALOG entry instead whenever a doc needs a *confidential*
# sensitivity tag or other precise metadata — auto-tagging always defaults to "internal".
_VENDOR_HINTS = {
    "sames": "sames_kremlin", "kremlin": "sames_kremlin", "fanuc": "fanuc",
    "mitsubishi": "mitsubishi", "vse": "vse_volumentechnik", "vhm": "vse_volumentechnik",
    "taikisha": "taikisha", "i-tips": "taikisha", "itips": "taikisha", "teipl": "teipl",
}
_DOCTYPE_HINTS = {
    "policy": "policy", "report": "report", "guide": "guide", "manual": "manual",
    "spec": "spec", "setup": "setup_guide", "error": "error_reference", "kt": "training",
}
_IT_HINTS = ("server", "backend", "disk", "db", "sync", "it-", "it_", "database")
# vendor -> category: physical robot/equipment manuals vs. the taikisha i-Tips software
# suite. Anything else (IT ops, policy, unrecognized vendor) defaults to "it_general".
_ROBOT_VENDORS = {"sames_kremlin", "fanuc", "mitsubishi", "vse_volumentechnik"}


def _slugify(filename: str) -> str:
    stem = os.path.splitext(filename)[0].lower()
    slug = "".join(c if c.isalnum() else "_" for c in stem)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")[:40]


def _infer_profile(filename: str) -> dict:
    """Best-effort metadata for a PDF with no explicit CATALOG entry. Never infers
    'confidential' — that flag must be a deliberate, human-reviewed choice."""
    low = filename.lower()
    vendor = next((v for k, v in _VENDOR_HINTS.items() if k in low), "unknown")
    doc_type = next((v for k, v in _DOCTYPE_HINTS.items() if k in low), "document")
    department = "IT" if any(h in low for h in _IT_HINTS) else "engineering"
    if vendor in _ROBOT_VENDORS:
        category = "robot"
    elif vendor == "taikisha":
        category = "itips"
    else:
        category = "it_general"
    return {"vendor": vendor, "product": _slugify(filename), "doc_type": doc_type,
            "department": department, "sensitivity": "internal", "category": category}


def _discover(keys_filter=None):
    """Merge explicit CATALOG entries with auto-discovered + auto-tagged PDFs found in
    data/ that have no CATALOG entry. This is what makes 'drop a PDF in data/, run
    ingest.py' work with zero code changes for the common case."""
    catalog = dict(CATALOG)
    referenced = {e["pdf"] for e in catalog.values()}
    try:
        on_disk = sorted(f for f in os.listdir(DATA) if f.lower().endswith(".pdf"))
    except FileNotFoundError:
        log.warning(f"data folder not found: {DATA}")
        on_disk = []

    for fname in on_disk:
        if fname in referenced:
            continue
        key = _slugify(fname)
        profile = _infer_profile(fname)
        catalog[key] = {"pdf": fname, "profile": profile}
        log.info(f"auto-discovered [{key}] {fname} -> {profile} "
                  f"(add an explicit CATALOG entry to override)")

    missing = sorted(referenced - set(on_disk))
    if missing:
        log.warning(f"{len(missing)} catalog PDF(s) missing from data/: {missing}")

    if keys_filter:
        return {k: v for k, v in catalog.items() if any(w in k for w in keys_filter)}
    return catalog


def main():
    wanted = sys.argv[1:] or None
    catalog = _discover(wanted)
    keys = list(catalog)

    all_stats, failed = [], []
    for key in keys:
        entry = catalog[key]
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
