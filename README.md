# my_rag — Offline Industrial-Manual RAG Pipeline

A **100% offline** retrieval pipeline purpose-built for industrial **robot & paint-robot
documentation** — FANUC, Mitsubishi, and SAMES Kremlin (PPH bells, Nanogun, color-change,
electrostatic sprayers). No cloud APIs, no telemetry. Every model runs locally.

Built to run on a **6GB VRAM** dev GPU (RTX A1000) and scale to a **16GB** box (RTX A4000).

---

## Why this pipeline is different

Robot manuals are not blog posts. They are full of **exact strings** (alarm codes, part
numbers), **tables** (parameters, flow rates, kV), **numbered procedures**, and **safety
blocks**. Pure semantic (dense) search fails on all of these. So the core design choice is
**hybrid retrieval**:

| Manual content              | Handled by                                        |
|-----------------------------|---------------------------------------------------|
| Alarm/fault codes           | **Sparse** vectors (exact lexical match)          |
| Part / model numbers        | **Sparse** vectors + regex metadata               |
| Parameter / spec tables     | Table-aware extraction, kept as intact units      |
| Numbered procedures         | Structure-aware chunking (never split a procedure)|
| WARNING / CAUTION           | Kept attached to parent section                   |
| Per-vendor vocabulary       | `vendor` metadata tag → filter by robot brand     |

`bge-m3` gives us **dense + sparse in a single model**, which is why it anchors the design.

---

## The stack (all local)

| Stage        | Choice                              | Notes                                    |
|--------------|-------------------------------------|------------------------------------------|
| Embedding    | `BAAI/bge-m3`                       | dense 1024d + sparse, 8192 ctx           |
| Fallback     | `BAAI/bge-large-en-v1.5`            | also 1024d → DB dimension never changes  |
| Vector DB    | Qdrant (local, on-disk)             | named vectors: `dense` + `sparse` (RRF)  |
| Reranker     | `BAAI/bge-reranker-v2-m3`           | cross-encoder, precision boost           |
| PDF extract  | PyMuPDF + pdfplumber + Tesseract    | text + tables + OCR fallback             |

### 6GB VRAM budget (dev box)
- Ingestion phase: only the embedder is resident (~2.3GB fp16) → fits comfortably.
- Query phase: embedder (~2.3GB) + reranker (~2.2GB) ≈ 4.5GB → fits. Reranker can be
  forced to CPU via `MYRAG_RERANKER_DEVICE=cpu` if you ever run out of headroom.

---

## Layout

```
my_rag/
├── myrag/
│   ├── settings.py          # central config (env-driven, VRAM-aware)
│   ├── core/
│   │   ├── device.py        # GPU detect + VRAM budget + fp16 decision
│   │   ├── embeddings.py    # bge-m3 hybrid (dense+sparse) w/ fallback
│   │   └── reranker.py      # bge-reranker-v2-m3
│   ├── ingestion/           # loaders + chunking + metadata enrichment   [next]
│   ├── store/               # Qdrant hybrid collection + upsert          [next]
│   └── retrieval/           # hybrid search + rerank                     [next]
├── scripts/                 # ingest.py, search.py CLIs                  [next]
└── data/
    ├── raw/                 # ← drop your FANUC / Kremlin / Mitsubishi PDFs here
    ├── processed/           # parsed + chunked JSON (audit trail)
    └── qdrant/              # on-disk vector store
```

---

## Build roadmap

- [x] **Step 1 — Model layer**: device budget, hybrid embedder + fallback, reranker
- [ ] **Step 2 — Extraction**: PDF (text/table/OCR) loaders tuned for manuals
- [ ] **Step 3 — Chunking + enrichment**: structure-aware chunks, vendor/code/table metadata
- [ ] **Step 4 — Store**: Qdrant hybrid collection, batched upsert
- [ ] **Step 5 — Retrieval**: hybrid search (dense+sparse fusion) → rerank
- [ ] **Step 6 — CLIs + eval** on real manuals

---

## Setup

```bash
cd my_rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# First run downloads models from HuggingFace; afterwards it's fully offline.
# To hard-enforce offline once cached:  export HF_HUB_OFFLINE=1
```
