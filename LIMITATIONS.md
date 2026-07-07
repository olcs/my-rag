# Why the app is less "smart" than Claude reading the docs — honest limitations

You asked a sharp question: *"You (Claude) can read these documents and understand them — why can't
this application? Is it just GPU, or is it a real limitation?"*

Short answer: **it is partly resources, but mostly it is that the app and I are doing two
fundamentally different things.** Below is the honest breakdown, split into what more GPU/hardware
*fixes* vs. what it *cannot* fix.

---

## The core difference (read this first)

**I am not doing RAG.** When you give me a document, I read the **entire document at once** with a
**frontier-scale model** (very large, heavily trained). I hold the whole thing — every table, every
cross-reference — in my head at the same time.

**The app does RAG with a small model.** For each question it:
1. does **not** see the whole document — it *retrieves* only the top ~5 chunks,
2. feeds those chunks to **llama3.2:3b** — a 3-billion-parameter model.

So the gap is really: **(frontier model vs 3B model) + (whole document vs 5 retrieved fragments) +
(clean text vs PDF-extracted text).** Three separate gaps, stacked.

---

## A. Limitations that MORE GPU / a bigger model FIXES

These are resource-bound. On your A4000 with `llama3.1:8b` (or larger), they shrink a lot.

1. **The LLM is tiny (biggest single factor).** `llama3.2:3b` is ~3B parameters; frontier models are
   hundreds of billions. A small model is measurably weaker at: synthesising a clean answer,
   reproducing **exact** part numbers/commands (we saw it paraphrase `lsblk -o NAME,SIZE,...` down to
   `-o NAME,MODEL`), following multi-rule instructions, and reading messy flattened tables. A bigger
   model does all of these better. **This is the #1 thing holding quality back, and it is fixable.**
2. **Reranking is slow on CPU** (~20 s/query) because the 8 GB laptop VRAM is full. On the A4000 the
   reranker runs on GPU (~2 s). Speed, not correctness — but it makes iteration painful here.

**Bottom line for A:** a large fraction of "not that smart" is simply the 3B model on an 8 GB laptop.
Move to the A4000 + an 8B (or bigger) model and answer quality jumps.

---

## B. Limitations that MORE GPU does NOT fix (architectural — inherent to RAG)

These stay even with unlimited hardware, because they come from the *design*, not the compute.

1. **Retrieval is a lossy bottleneck.** The app only ever sees the **top-k chunks** it retrieved — never
   the whole document. If the chunk containing the answer isn't retrieved (or a table row got split from
   its header), the model literally cannot answer it, no matter how big the model is. I don't have this
   bottleneck because I read the whole doc. *(Our eval caught this: 2 legit questions were refused
   because their answer-chunk scored just below the relevance gate.)*
2. **Chunking fragments the document.** To index it, the PDF is cut into pieces. Dense spec tables (like
   the VHM K-factor / flow-range tables) get split, and context that spans a chunk boundary is lost. I
   read the table whole; the app sees fragments.
3. **PDF extraction is imperfect.** The app works on Docling-extracted text, which carries artifacts
   (the `noerro r` command, mangled table cells, weird spacing). A visual table becomes a flattened
   string like `VHM 01-2, K-factor = approx. 22,000`. Garbage-in stays garbage-out — a bigger model
   reads it a bit better, but the original layout is already partly gone.
4. **Deliberate grounding constraint.** We *intentionally* forbid the app from using outside knowledge
   (zero-hallucination). So even when the small model "knows" something, it must answer only from the
   retrieved chunks. That is a feature (trust), but it caps "cleverness" on purpose.

---

## C. So why use RAG at all, if reading the whole doc is better?

Because **reading the whole corpus doesn't scale.** I can read *one* document. Your on-site system must
answer over **many** manuals (and you keep adding more) — you cannot stuff thousands of pages into a
model's context for every question. RAG trades a little accuracy for things you actually need:

- **Scale** — search thousands of docs, not one.
- **Citations** — every answer points to its source (auditable, safety-critical).
- **Privacy** — runs fully on-prem, no data leaves the site.
- **Freshness** — add a document and it's searchable immediately.

RAG is the right engineering choice for your goal; it just isn't the same thing as a frontier model
reading a single PDF.

---

## What would close the gap (concrete, in priority order)

1. **Bigger LLM on the A4000** (`llama3.1:8b` → larger). Fixes most of A. Highest impact.
2. **Table-aware handling** (Text-to-SQL / structured extraction for spec tables) — directly attacks
   B2/B3 for the exact-number questions where RAG is weakest.
3. **Better extraction** (OCR/layout models on hard PDFs) — reduces B3.
4. **Retrieve more / smarter** (more chunks, section-aware retrieval, "read the whole small doc" mode
   when a doc is short) — reduces B1.

## Honest bottom line
The app will **never** equal a frontier model reading one document — and it doesn't need to. Its job is
to be a **scalable, private, cited assistant over many documents**, and at that it's doing well (our eval
showed **100% retrieval accuracy**). Today's biggest limiter is the **3B model on 8 GB** (fixable with the
A4000 + a bigger model); the deeper, permanent limits are **retrieval + chunking + extraction**, which we
mitigate but never fully remove. That is the nature of RAG, not a bug in this build.
