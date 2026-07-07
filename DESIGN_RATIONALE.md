# Design rationale — how to defend every layer (with the numbers)

Use this to whiteboard the system and answer "why this, why not that" at each layer. It is
**not** LangChain — every layer is hand-built with direct libraries, on purpose (control,
fewer dependencies, debuggability — we could tune the gate, dedup, router because nothing
is hidden behind a framework).

The flow to draw (left→right): **PDF → extract → chunk → embed → index → | question →
route → retrieve (hybrid) → rerank → gate → generate → answer**.

---

## 1. File handling: extraction → ingestion

**What:** PDF → structure-aware text + tables + figures, then chunks. Tool: **Docling**
(TableFormer for tables), **OCR OFF**.

**Why Docling / why OCR off:**
- Our corpus is **table-heavy** (flow-meter specs, catalogs, part-number tables). Docling's
  TableFormer reconstructs table structure; plain text extractors flatten it into mush.
- The PDFs are **digital text PDFs**, not scans → OCR would only *add* errors and latency.
  OCR is for scanned images; turning it off is the correct call here.

**Why not the alternatives:**
- *PyPDF2 / pdfplumber:* raw text, loses tables + heading structure.
- *unstructured:* fine, but weaker table reconstruction than TableFormer for our docs.
- *OCR (Tesseract) on:* slower + introduces character errors on already-clean text.

**Numbers / cost:** extraction is **offline** (ingestion only) → **zero runtime VRAM**. It's a
one-time cost per document, and our SHA-256 dedup means a re-added file costs ~0.

---

## 2. Chunking

**What:** structure-aware `HybridChunker` (tokenizer = bge-m3, **max 1024 tokens/chunk**) +
a refine pass (classify toc/index/boilerplate, merge undersized fragments).

**Why:** the chunk must fit the embedder's token budget; structure-aware splitting keeps a
heading + its table/steps together; refine fixes fragmentation.

**Why not fixed-size (e.g. 500 chars):** it cuts tables and sentences mid-way and destroys
context — the #1 reason naive RAG retrieves garbage.

**Numbers:** measured **238 → 153 chunks** after refine, **56 → 10** tiny fragments rescued,
**zero text lost** (every original chunk preserved verbatim). Cap 1024 (bge-m3 supports 8192,
but smaller chunks = more precise retrieval).

---

## 3. Embedding — bge-m3 (is it quantised? → fp16)

**What:** one model produces **dense (1024-dim, meaning)** + **sparse (lexical, exact terms)**.
Precision: **fp16** on GPU (half precision — not 4-bit; could go int8 to shrink further).

**Why bge-m3 specifically:**
- **Hybrid from one model** — dense finds by *meaning*, sparse finds by *exact token*
  (part numbers like `SRVO-023`, `GNM 300`, `910028627-010`). Industrial manuals live and die
  on exact identifiers, so sparse matters a lot.
- **1024 dims** = the sweet spot: 384 (bge-small) is too weak; 4096 wastes memory/compute.
- **Local** → data never leaves the site (mandatory for on-prem industrial docs).

**Why not:**
- *OpenAI text-embedding-3:* cloud (privacy + cost), and **no sparse vectors**.
- *Dense-only models:* miss exact-term matches — fatal for part-number lookups.

**Numbers:** **~1.15 GB VRAM (fp16, measured)**; ~50 ms to embed a query on GPU; 149 chunks
embedded in ~12 s. Hybrid retrieval scored **nDCG@2 = 0.99, MRR = 1.0, hit-rate = 1.0** on the
eval — near-perfect *retrieval*.

---

## 4. Reranker — bge-reranker-v2-m3 (cross-encoder)

**What:** re-scores the top candidates by reading **[query, passage] together**.

**Why a reranker at all (bi-encoder vs cross-encoder):**
- The embedder is a **bi-encoder** — it scores the query and passage *separately*, then
  compares vectors. Fast, but coarse: it can't tell *this exact chunk* answers *this exact
  question*.
- A **cross-encoder** feeds query+passage through one transformer together → far more precise
  relevance, but too slow to run on the whole corpus.
- So the classic **funnel**: bi-encoder retrieves ~50 cheaply → cross-encoder reranks ~12–20
  precisely. Best of both.

**Why bge-reranker-v2-m3:** same family as bge-m3 (multilingual, consistent), strong.

**Numbers:** ~2.3 GB VRAM. Latency (measured): **GPU ≈ 2.4 s** for 20 candidates; **CPU ≈ 20 s**
(why we split CPU/GPU by machine — see the VRAM budget below). It's what promotes the *right*
chunk to #1 (fixed a case where the doc was right but the section wasn't).

---

## 5. Fallback — bge-large-en-v1.5

**What:** if bge-m3 fails to load, fall back to bge-large (**also 1024-dim**, dense-only).

**Why this one:** the fallback is **1024-dim too**, so the Qdrant collection dimension never
changes — no re-indexing needed. Graceful degradation: dense-only search still works, sparse
just switches off. Robustness for a production box.

---

## 6. Vector DB — Qdrant

**Why:** it natively supports **named vectors (dense + sparse)** for hybrid search, **metadata
filtering** (our security `exclude=confidential` + routing `where=product`), and runs both
embedded and as a **server** (concurrent access + dashboard). Rust-fast.

**Why not:** FAISS (no metadata filter, no sparse, no server), Pinecone/Weaviate (cloud →
privacy/cost), Chroma (weaker hybrid). RRF fuses the dense + sparse rankings.

---

## 7. LLM — llama3.2:3b now → llama3.1:8b on the A4000 (**quantised, yes**)

**Is it quantised?** **Yes — 4-bit (GGUF Q4) via Ollama.** That's the whole reason it fits.

**Why quantise:** 4-bit cuts the model ~4× vs fp16 with only a small quality drop → it fits
8/16 GB VRAM and runs fast. Mandatory for local deployment.

**Why local (Ollama):** on-prem privacy, no API cost, offline.

**Why 3b→8b:** 3b proves the plumbing on the laptop; the eval showed 3b is **weak on exact
values (44% match)** even when retrieval is perfect → the 8B on the A4000 is the fix.

---

## 8. THE VRAM CALCULATION (the core "why CPU vs GPU" answer)

This is the number that explains the whole device strategy.

**Laptop — RTX A1000, 8 GB (usable ≈ 5.7 GB after display):**
```
  LLM  llama3.2:3b Q4 (Ollama) .......  ~2.7 GB
  Embedder bge-m3 fp16 ...............  ~1.15 GB
  Reranker bge-reranker fp16 ........   ~2.3 GB
  ------------------------------------------------
  all on GPU ........................   ~6.15 GB  →  OOM on ~5.7 GB usable
```
→ **So the reranker is forced to CPU** (frees ~2.3 GB), and the query slows to ~20–30 s.
We *proved* this: putting the reranker on GPU next to Ollama threw CUDA OOM.

**Server — RTX A4000, 16 GB:**
```
  LLM  llama3.1:8b Q4 ...............   ~4.8 GB
  Embedder bge-m3 fp16 .............    ~1.15 GB
  Reranker bge-reranker fp16 .......    ~2.3 GB
  ------------------------------------------------
  all on GPU .......................    ~8.3 GB  →  fits in 16 GB, ~7 GB headroom
```
→ **Everything on GPU** (`RERANK_DEVICE=cuda`), query ≈ 5 s, bigger LLM, better answers.

**That single table justifies:** reranker-on-CPU on the laptop, the `RERANK_DEVICE` env switch,
and why the A4000 is the real deployment target.

---

## 9. What it solves
- **Scale + privacy + citations:** searchable, on-prem, source-cited answers over *many*
  manuals — impossible to get by pasting one PDF into a model.
- **Hybrid retrieval:** meaning *and* exact identifiers (part numbers, codes).
- **Security/routing:** metadata filters keep confidential docs from unauthorized users.
- **Zero-hallucination posture:** grounded prompt + relevance gate → refuses rather than invents.

## 9b. Exact-value fast path — Text-to-SQL (implemented)

**Problem measured:** a 3B LLM reads dense spec tables poorly — exact-value match was **44%**
even when retrieval was perfect. Reading a flattened grid, it fuzzes numbers.

**Fix:** every table Docling extracts is lifted into a generic long-format SQLite store
(`table_cells(doc, row_header, col_header, value)`). A spec/lookup question is matched
**deterministically against the store's own vocabulary** — row entities (`VHM 01-2`) and
column attributes (`K-factor`) — so no LLM is needed to parse it. A hit requires **both** an
entity and an attribute to match (the guard that keeps prose questions out), then the exact
cell value is returned with its source.

**Result (measured):** table questions answered in **~2 ms** with the **verbatim** value
(e.g. `K-factor of VHM 02-2 → approx. 4,400`), zero hallucination, vs ~27 s and 44% before.
Prose questions fall through untouched to normal RAG. Built in `myrag/tables.py`, wired into
`pipeline.ask()` before retrieval; the store is rebuilt by `scripts/index.py` and on live add.

## 10. Limitations (be honest — see LIMITATIONS.md)
- **Small LLM** → weak *prose* exact-value fidelity; numeric/spec table lookups are now
  handled by the Text-to-SQL fast path above (§9b). The 8B on the A4000 lifts the rest.
- **Retrieval bottleneck** → the model only sees top-k chunks, never the whole doc.
- **Chunking/extraction losses** → tables fragment; PDF text layers carry artifacts.
- These are inherent to RAG (mitigated, never fully removed) — the trade for scale.
