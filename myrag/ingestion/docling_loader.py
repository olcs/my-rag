"""
Docling extraction engine — lossless, structure-preserving, offline.

Pipeline per document:
  1. Convert with Docling (layout + TableFormer vision models). OCR OFF — all our
     PDFs are text PDFs; screenshots/diagrams are kept as *display assets*, not read.
  2. Persist the FULL DoclingDocument as JSON  → nothing is lost; chunks are derived,
     the lossless structure is always recoverable.
  3. Save every figure/screenshot as a PNG asset, mapped by page.
  4. Chunk with Docling's structure-aware HybridChunker (keeps heading context and
     serializes tables INTO the chunk text → exact numbers survive).
  5. Emit clean, normalized chunk records with deterministic IDs + rich metadata
     (vendor / product / doc_type / department / sensitivity / heading path / pages /
     linked screenshots).

Design decisions proven on the real corpus:
  * tables (Vision spec, IT policy) → TableFormer, cell-matched to the text layer.
  * screenshots (i-Tips) → saved & linked by page, NOT OCR'd (description carries meaning).
  * diagrams (SAMES) → saved as assets alongside their surrounding text.
"""

from __future__ import annotations
import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field, asdict

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel
from transformers import AutoTokenizer

from myrag.obs import get_logger
from myrag.text_utils import normalize_text
from myrag.ingestion.smart_chunk import refine

log = get_logger("myrag.docling")

_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # stable namespace for chunk IDs

# Content-image filters: icons/logos are small; banners/watermarks repeat across pages.
_MIN_IMG_W, _MIN_IMG_H = 220, 140

# Smart chunking: measure length with the SAME tokenizer that will embed the chunks
# (bge-m3), so chunk sizes match the model's real token budget — no silent overflow.
from myrag import config
EMBED_MODEL = config.EMBED_MODEL
DEFAULT_MAX_TOKENS = config.CHUNK_MAX_TOKENS   # keeps tables/screens/policy clauses whole

_hf_tok = None
_chunker = None


def _get_chunker(max_tokens: int = DEFAULT_MAX_TOKENS) -> HybridChunker:
    """Structure-aware chunker aligned to the embedder's tokenizer (built once)."""
    global _hf_tok, _chunker
    if _chunker is None:
        _hf_tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        tok = HuggingFaceTokenizer(tokenizer=_hf_tok, max_tokens=max_tokens)
        _chunker = HybridChunker(
            tokenizer=tok,
            merge_peers=True,           # fuse tiny same-section fragments
            repeat_table_header=True,   # split tables keep their header row
        )
        log.info(f"chunker ready — tokenizer={EMBED_MODEL}, max_tokens={max_tokens}")
    return _chunker


def _count_tokens(text: str) -> int:
    return len(_hf_tok.encode(text, add_special_tokens=False))


# ── Converter ────────────────────────────────────────────────────────────────────
def build_converter(do_ocr: bool = False) -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = do_ocr                       # OFF: text PDFs, no image-text scraping
    opts.generate_picture_images = True        # keep screenshots/diagrams as assets
    opts.images_scale = 2.0                     # 2x for legible saved images
    opts.do_table_structure = True             # TableFormer on
    opts.table_structure_options.do_cell_matching = True  # map cells to real text layer
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()[:16]


# Public alias — content hash of a file, used for duplicate detection before ingest.
def file_sha256(path: str) -> str:
    return _sha256(path)


def _save_pictures(doc, image_dir: str, n_pages: int) -> dict[int, list[str]]:
    """Save only CONTENT pictures (drop icons + repeating logos/watermarks).

    Returns {page_no: [relative_paths]}.
    """
    os.makedirs(image_dir, exist_ok=True)

    # Pass 1 — gather every picture with its pixel hash + pages.
    entries = []                       # (idx, PIL, w, h, hash, [pages])
    hash_pages: dict[str, set] = {}
    for i, pic in enumerate(doc.pictures):
        try:
            im = pic.get_image(doc)
        except Exception as e:
            log.warning(f"picture read failed ({pic.self_ref}): {e}")
            continue
        if im is None:
            continue
        w, h = im.size
        hsh = hashlib.md5(im.tobytes()).hexdigest()
        pages = [p.page_no for p in pic.prov]
        entries.append((i, im, w, h, hsh, pages))
        hash_pages.setdefault(hsh, set()).update(pages)

    # An image on ≥3 pages (or >30% of them) is a logo/watermark/header → boilerplate.
    boiler_min = max(3, int(0.3 * n_pages))
    boilerplate = {h for h, pgs in hash_pages.items() if len(pgs) >= boiler_min}

    # Pass 2 — save only unique, content-sized pictures.
    page_to_paths: dict[int, list[str]] = {}
    kept = dropped_small = dropped_boiler = 0
    for i, im, w, h, hsh, pages in entries:
        if hsh in boilerplate:
            dropped_boiler += 1
            continue
        if w < _MIN_IMG_W or h < _MIN_IMG_H:
            dropped_small += 1
            continue
        path = os.path.join(image_dir, f"pic_{i:04d}.png")
        im.save(path)
        rel = os.path.relpath(path, image_dir)
        for p in pages:
            page_to_paths.setdefault(p, []).append(rel)
        kept += 1

    log.info(f"images: kept {kept} content | dropped {dropped_small} icons, "
             f"{dropped_boiler} boilerplate")
    return page_to_paths


# ── Chunk record ─────────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    id: str
    text: str
    images: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def load_document(pdf_path: str, out_dir: str, profile: dict, do_ocr: bool = False) -> dict:
    """Extract one document → lossless JSON + linked images + clean chunk records.

    Returns a stats dict; writes:
      out_dir/docling.json   (full-fidelity structure — nothing lost)
      out_dir/images/*.png   (screenshots / diagrams)
      out_dir/chunks.json    (embed-ready chunk records)
    """
    name = os.path.basename(pdf_path)
    doc_sha = _sha256(pdf_path)
    image_dir = os.path.join(out_dir, "images")
    os.makedirs(out_dir, exist_ok=True)

    log.info(f"[{name}] converting (ocr={do_ocr})...")
    doc = build_converter(do_ocr=do_ocr).convert(pdf_path).document
    n_pages = doc.num_pages()
    log.info(f"[{name}] {n_pages} pages | texts={len(doc.texts)} "
             f"tables={len(doc.tables)} pictures={len(doc.pictures)}")

    # 1) lossless full structure
    with open(os.path.join(out_dir, "docling.json"), "w", encoding="utf-8") as f:
        json.dump(doc.export_to_dict(), f, ensure_ascii=False)

    # 2) images as display assets, mapped by page
    page_to_paths = _save_pictures(doc, image_dir, n_pages)

    # 3) structure-aware chunking (bge-m3-tokenizer aligned)
    chunker = _get_chunker()
    chunks: list[Chunk] = []
    for idx, ch in enumerate(chunker.chunk(doc)):
        items = ch.meta.doc_items
        pages = sorted({p.page_no for it in items for p in it.prov})
        headings = [normalize_text(h) for h in (ch.meta.headings or [])]
        has_table = any(getattr(it, "label", None) == DocItemLabel.TABLE for it in items)

        images: list[str] = []
        for pg in pages:
            for img in page_to_paths.get(pg, []):
                if img not in images:
                    images.append(img)

        text = normalize_text(chunker.contextualize(ch))
        if not text:
            continue

        chunks.append(Chunk(
            id=str(uuid.uuid5(_NS, f"{name}:{idx}")),
            text=text,
            images=images,
            metadata={
                **profile,
                "source": name,
                "doc_sha": doc_sha,
                "chunk_index": idx,
                "heading_path": " > ".join(headings) if headings else None,
                "section": headings[-1] if headings else None,
                "pages": pages,
                "has_table": has_table,
                "n_images": len(images),
                "n_chars": len(text),
                "n_tokens": _count_tokens(text),
            },
        ))

    # 4) smart refine — classify noise (toc/index/boilerplate) + rescue undersized
    #    fragments so procedures travel whole. Nothing dropped; embed flag marks content.
    refined = refine([asdict(c) for c in chunks], name, _count_tokens)

    with open(os.path.join(out_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(refined, f, ensure_ascii=False, indent=2)

    content = [c for c in refined if c["metadata"]["embed"]]
    toks = [c["metadata"]["n_tokens"] for c in content] or [0]
    stats = {
        "source": name, "pages": n_pages, "chunks": len(refined),
        "content_chunks": len(content),
        "tables": len(doc.tables), "images": sum(len(v) for v in page_to_paths.values()),
        "chunks_with_table": sum(1 for c in refined if c["metadata"]["has_table"]),
        "chunks_with_image": sum(1 for c in refined if c["images"]),
        "max_tokens": max(toks), "median_tokens": sorted(toks)[len(toks) // 2],
    }
    log.info(f"[{name}] wrote {len(chunks)} chunks → {out_dir}/chunks.json")
    return stats
