

## 1. The four places data lives

| Store | Path | What's in it | Written by |
|---|---|---|---|
| **Processed audit trail** | `data/processed/<key>/` | `docling.json` (lossless extraction), `images/*.png`, `chunks.json` | [`load_document`](myrag/ingestion/docling_loader.py#L162) |
| **Qdrant collection `myrag`** | `data/qdrant/` (embedded) or server | 1 point per content chunk: dense vector + sparse vector + full metadata payload | [`QdrantStore.upsert`](myrag/store/__init__.py#L79) |
| **Table store** | `data/tables.db` (SQLite) | every table cell in long format — the exact-value answer path | [`tables.build_table_store`](myrag/tables.py#L145) |
| **Query log** | `data/rag_logs.db` + `logs/queries.jsonl` | every question, answer, timing, feedback | [`db.log_query`](myrag/db.py) via [`RagPipeline._append_log`](myrag/pipeline.py#L256) |

Key idea: **chunks are derived, never the source of truth.** `docling.json` keeps the
full extraction, so you can re-chunk with different rules without re-running the
(slow) PDF conversion. Noise chunks (TOC/index/boilerplate) stay in `chunks.json` with
`embed: false` — they are *excluded from Qdrant*, not deleted.

---

## 2. The write path — PDF → Qdrant, function by function

Run order: `python scripts/ingest.py` then `python scripts/index.py`.

### Step 1 — `scripts/ingest.py`: PDF → chunks.json
1. [`CATALOG`](scripts/ingest.py#L26) — hand-written metadata per known PDF: `vendor`,
   `product`, `doc_type`, `department`, `sensitivity`, `category`. **This dict IS the
   metadata layer** — everything you can later filter on starts here.
2. [`_discover`](scripts/ingest.py#L138) — merges the catalog with any extra PDF found in
   `data/`, auto-tagging it via [`_infer_profile`](scripts/ingest.py#L121) (never infers
   `confidential` — that must be a human decision in the catalog).
3. For each PDF it calls [`load_document`](myrag/ingestion/docling_loader.py#L162), which:
   - converts with Docling ([`build_converter`](myrag/ingestion/docling_loader.py#L78) —
     OCR off, TableFormer on, images kept),
   - writes the **lossless** `docling.json`,
   - saves content images via [`_save_pictures`](myrag/ingestion/docling_loader.py#L103)
     (drops icons by size and repeating logos/watermarks by pixel-hash),
   - chunks with Docling's structure-aware `HybridChunker`
     ([`_get_chunker`](myrag/ingestion/docling_loader.py#L58)) — measured with the
     **bge-m3 tokenizer** so chunk size matches the embedder's real budget,
   - builds one record per chunk with a **deterministic id**
     (`uuid5(namespace, f"{filename}:{index}")` — re-ingesting the same doc overwrites
     instead of duplicating) and the full metadata (profile + `source`, `doc_sha`,
     `heading_path`, `section`, `pages`, `has_table`, token counts),
   - hands everything to [`refine`](myrag/ingestion/smart_chunk.py#L157), which
     [`classify`](myrag/ingestion/smart_chunk.py#L56)-tags each chunk
     (`content|toc|index|boilerplate`), [`merge`](myrag/ingestion/smart_chunk.py#L117)s
     undersized *content* fragments (procedures travel whole; never across a page gap,
     never past 384 tokens), and sets **`embed: true` only for content**,
   - writes `chunks.json`.

### Step 2 — `scripts/index.py`: chunks.json → Qdrant + tables.db
1. [`load_content_chunks`](scripts/index.py#L29) — globs every
   `data/processed/*/chunks.json`, keeps only `metadata.embed == true`.
2. [`HybridEmbedder.embed`](myrag/core/embeddings.py#L62) — bge-m3 returns, per chunk,
   `{dense: [1024 floats], sparse: {indices, values}}` (sparse = lexical token weights,
   converted for Qdrant by [`_to_sparse`](myrag/core/embeddings.py#L30)). If bge-m3 can't
   load, falls back to bge-large (also 1024-d, `sparse: None`) — collection dimension
   never changes.
3. [`QdrantStore.ensure_collection(recreate=True)`](myrag/store/__init__.py#L61) —
   creates the collection with **two named vectors per point**:
   `"dense"` (1024-d cosine) + `"sparse"` (Qdrant sparse slot).
4. [`QdrantStore.upsert`](myrag/store/__init__.py#L79) — builds one `PointStruct` per
   chunk: `id` = the deterministic chunk id, `vector` = the named dense+sparse pair,
   `payload` = **the chunk text plus its entire metadata dict**, batched 64 at a time.

   A stored point looks like this:
   ```json
   {
     "id": "6f0c…",                       // uuid5(source_filename:chunk_index)
     "vector": { "dense": [1024 floats], "sparse": {"indices": […], "values": […]} },
     "payload": {
       "text": "…the chunk text (this is what the LLM reads)…",
       "source": "8-SAMES GNM 300 USB MODE ( 6449 ).pdf",
       "doc_sha": "a1b2c3…",              // duplicate detection
       "vendor": "sames_kremlin", "product": "gnm-300", "doc_type": "manual",
       "department": "engineering", "sensitivity": "confidential", "category": "robot",
       "heading_path": "4 Operation > 4.2 USB mode", "section": "4.2 USB mode",
       "pages": [12, 13], "has_table": false, "n_tokens": 231
     }
   }
   ```
   Every filter, citation, and security rule downstream reads from this payload.
5. [`tables.build_table_store`](myrag/tables.py#L145) — re-reads each `docling.json`,
   walks every extracted table grid with [`_iter_rows`](myrag/tables.py#L92) (handles
   banner rows, two-row merged headers, entity column detection), and inserts long-format
   rows into SQLite: `table_cells(doc, table_id, row_idx, col_idx, row_header,
   col_header, value)`. One generic schema fits *any* table — no per-table modeling.
6. The script ends with a **routing proof** — 5 known queries must hit the right manual.

### Live path — [`RagPipeline.add_document`](myrag/pipeline.py#L216)
Same steps for one uploaded PDF, but **incremental**: dedup by content hash first
([`doc_sha_exists`](myrag/store/__init__.py#L139)), `ensure_collection()` *without*
recreate, upsert only the new chunks, clear the answer cache, rebuild the table store.
No full rebuild — a new doc is answerable in seconds.

---

## 3. Extraction & relations — is anything lost between PDF and answer?

Short answer: **no.** The pipeline is lossless by design all the way to the vector step,
and the vector step is only used for *finding* a chunk — never for *answering*. The
original text travels alongside its vector at every stage. Here is the exact chain, with
the code that guarantees it.

### 3.1 What extracts the info: Docling (layout model + TableFormer)

Extraction is configured in [`build_converter`](myrag/ingestion/docling_loader.py#L78):

- **OCR is OFF** — all our PDFs have a real text layer, so we read the PDF's *own
  characters* instead of guessing at pixels. A part number in the output is the part
  number in the file, character for character.
- **TableFormer is ON, with `do_cell_matching=True`** — a vision model detects the table
  *grid*, but every cell's text is then matched back to the PDF's text layer. Structure
  is detected; content is copied, never re-read.
- **Figures/diagrams are saved as PNG assets** ([`_save_pictures`](myrag/ingestion/docling_loader.py#L103)),
  linked to their page — kept for display, deliberately not interpreted.

The two ML models used during ingestion (layout detection + TableFormer) only decide
**where structure is** — what's a heading, what's a table, what's a paragraph. They never
write text. **No generative model touches the data at ingestion time**, so no "model
imagination" can ever enter the stored corpus. Everything stored is either the PDF's own
text or deterministic metadata computed by our code.

### 3.2 How the relations are made (and what carries them)

There is no foreign-key schema linking chunks to documents — the relation model is
**denormalized into every chunk's metadata** at creation time
([`load_document`](myrag/ingestion/docling_loader.py#L191)), and travels with the chunk
into every store:

| Relation | Carried by | Where it's built |
|---|---|---|
| chunk → its document | `source` (filename) + `doc_sha` (content hash) | [`load_document`](myrag/ingestion/docling_loader.py#L162) |
| chunk → its position | deterministic `id` = `uuid5(source:index)` + `chunk_index` | same |
| chunk → its section | `heading_path` (`"4 Operation > 4.2 USB mode"`) + `section` | from the HybridChunker's heading context |
| chunk → its pages | `pages` list, from Docling's per-item provenance | same |
| chunk → its figures | `images` list, joined by page number | [`load_document`](myrag/ingestion/docling_loader.py#L197) |
| chunk → business context | `vendor / product / doc_type / department / sensitivity / category` | the [`CATALOG`](scripts/ingest.py#L26) profile, copied into every chunk |
| table cell → its table | `(doc, table_id, row_idx, col_idx)` + `row_header` / `col_header` | [`build_table_store`](myrag/tables.py#L145) |

Because [`QdrantStore.upsert`](myrag/store/__init__.py#L79) copies **the whole metadata
dict into the point's payload** (`payload = {"text": ..., **chunk["metadata"]}`), every
one of these relations survives into the vector store. That's why retrieval can filter by
`sensitivity`, cite `source` + `section`, and show page numbers — it just reads them back
out of the payload it stored.

### 3.3 Stage by stage: what transforms, what's preserved, what's lost

| Stage | What happens | Is anything lost? |
|---|---|---|
| PDF → `docling.json` | full structure extraction | **No** — the complete DoclingDocument is saved to disk first. Chunks are *derived* from it; you can always re-chunk without re-extracting. |
| → chunks (HybridChunker) | structure-aware splitting | **No text lost.** `contextualize()` writes the heading path *into* each chunk's text, so a chunk still "knows" its section even standing alone; split tables repeat their header row. |
| → [`refine`](myrag/ingestion/smart_chunk.py#L157) | noise tagged, tiny fragments merged | **Nothing deleted** — TOC/index/boilerplate stay in `chunks.json` with `embed: false` (just kept out of the search index). A merge unions pages + images and records `merged_from`, so lineage is auditable. |
| → embedding | text → 1024-d dense + sparse vectors | **Yes — deliberately.** A vector is a lossy *fingerprint used only to find the chunk*. The exact text rides along in the payload; nothing downstream ever reads meaning out of a vector. |
| → Qdrant upsert | chunk → point | **No** — text + full metadata copied verbatim into the payload. |
| → retrieval + rerank | scoring & ranking | **No text is altered.** The reranker may truncate at `RERANK_MAX_LEN` tokens — but that affects the *score only*; the full chunk text is what reaches the LLM ([rerank.py](myrag/core/rerank.py#L48)). |
| → generation | the LLM composes the answer | The **only** stage where a model writes text — and it's fenced: the relevance gate refuses before the LLM is called if nothing relevant was retrieved, the grounded prompt forbids outside knowledge and requires codes/commands character-for-character, and exact-value table questions **bypass the LLM entirely** ([`table_answer`](myrag/tables.py#L232)). |

### 3.4 Where meaning *can* drop — honest edge cases

- **Screenshots/diagrams are not read** (OCR off). Their surrounding text carries the
  meaning; the image is a display asset. Deliberate trade-off.
- **PDF text-layer defects** — some PDFs split a word inside a shell command
  (`conv=noerro r,sync`). We don't silently serve that: [`_SUSPECT_CMD`](myrag/ingestion/smart_chunk.py#L49)
  flags such chunks with `qa_suspect_cmd` metadata and a warning log for human review.
- **Retrieval is probabilistic** — dense/sparse search can miss. The failure mode is
  designed to be a *refusal* (the gate), never an improvised answer.

So end to end: extraction is a copy, chunking is a re-grouping, embedding is a lossy
index **of** the text but never a replacement **for** it, and storage keeps text +
relations together in one payload. The only generative step is the last one, and it is
gated and grounded.

---

## 4. The read path — how a stored point is found again

All in [`Retriever.retrieve`](myrag/core/retrieve.py#L32), called from
[`RagPipeline.ask_stream`](myrag/pipeline.py#L79):

1. [`embed_query`](myrag/core/embeddings.py#L79) — the question gets the same
   dense+sparse treatment as the chunks.
2. [`build_filter`](myrag/store/__init__.py#L28) — plain dicts → Qdrant `Filter`:
   `where={"category": "robot"}` (must match), `exclude={"sensitivity": "confidential"}`
   (must NOT match). Applied to **each branch before fusion** — a filtered-out chunk can
   never surface, whatever its score.
3. [`QdrantStore.search`](myrag/store/__init__.py#L97) — one `query_points` call with two
   `Prefetch` branches (dense top-N, sparse top-N) fused server-side by **Reciprocal
   Rank Fusion**. Sparse missing (fallback embedder) → clean dense-only degrade.
4. [`Reranker.rerank`](myrag/core/rerank.py#L56) — cross-encoder scores `[query, text]`
   pairs together, keeps top-5, sigmoid → `rerank_score` in 0..1.
5. The **relevance gate** in [`ask_stream`](myrag/pipeline.py#L123): top score < 0.45 ⇒
   refuse *without calling the LLM*.

Spec questions never reach vectors at all: [`table_answer`](myrag/tables.py#L232) matches
the question's tokens against `tables.db`'s own row/column vocabulary (entity AND
attribute both required — that dual guard keeps prose questions out) and returns the
exact cell.

---

## 5. Where to pick up development

| You want to… | Touch |
|---|---|
| Add/re-tag a document type | [`CATALOG`](scripts/ingest.py#L26) (then re-run ingest + index) |
| Change what's filterable | add the field to the profile → it lands in every payload automatically |
| Change chunking behavior | [`smart_chunk.py`](myrag/ingestion/smart_chunk.py) thresholds / [`config.CHUNK_MAX_TOKENS`](myrag/config.py#L59) |
| Tune retrieval quality | `MYRAG_CANDIDATES`, `MYRAG_TOP_K`, `MYRAG_MIN_RELEVANCE` in [config.py](myrag/config.py) — all env vars |
| Swap Qdrant embedded ↔ server | set/unset `QDRANT_URL` — nothing else changes |
| Change how tables answer | [`table_answer`](myrag/tables.py#L232) scoring / [`_iter_rows`](myrag/tables.py#L92) parsing |
| Change the answer style / grounding rules | [`GROUNDED_SYSTEM`](myrag/core/generate.py#L29) |
| Analyse what users asked | SQL against `data/rag_logs.db` (WAL — safe to read live), examples in [db.py](myrag/db.py) |

Golden rule when re-indexing: `scripts/index.py` **recreates** the collection (safe,
rebuilds all), `add_document` **upserts** (incremental). Chunk ids are deterministic, so
re-processing the same file can never create duplicates — and `doc_sha` catches renamed
copies of the same content before extraction even starts.
