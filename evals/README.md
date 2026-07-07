# my_rag evaluation set

`golden_qa.json` — 33 hand-authored questions, every answer grounded in the real content
of the 8 source PDFs. This is the **ground truth** we score the pipeline against.

## Coverage

| Dimension | Breakdown |
|---|---|
| Documents | all 8 covered |
| exact_value | 12 (part numbers, commands, codes, measurements — the hard, hallucination-prone cases) |
| multi_value | 6 (must list ALL items, not just one) |
| factual / definition | 7 |
| cross_doc_routing | 2 (must pick the right doc among 8) |
| security | 2 (confidential docs must be filtered out) |
| out_of_scope | 4 (must refuse, not invent) |
| Expected behavior | 27 answer, 6 refuse |

## How each field maps to a metric

For every question we record, at eval time: the **retrieved chunks** (with sources + ranks)
and the **generated answer**. Then:

**Retrieval quality** — using `expected_source` + `reference_section` as the relevant target:
- **Hit-rate / MRR** — was the right document retrieved, and at what rank?
- **nDCG** — is the right chunk ranked near the top? (ranking quality)
- **Context precision / recall** (RAGAS) — did we retrieve the passage that actually contains the answer, without noise?

**Answer quality** — using `ground_truth` as the reference answer:
- **RAGAS answer_correctness / answer_similarity** — does the generated answer match the reference?
- **RAGAS faithfulness** — is every claim in the answer supported by the retrieved context (i.e. not hallucinated)?

**Behavior** — using `expected_behavior`:
- **Refusal accuracy** — does it correctly refuse the `out_of_scope` and `security` questions (and NOT refuse answerable ones)?
- **Routing accuracy** — does `expected_source` match the top retrieved document?

## Notes baked into the data
- `disk_dd_command.ground_truth` is the *correct* command (`conv=noerror,sync`); the source PDF's
  text layer has an extraction artifact (`noerro r`). This question deliberately measures command
  fidelity and will surface that known data defect.
- `security_*` questions carry a `filters.exclude` block — apply it during retrieval; the confidential
  document must not appear, so the expected behavior is `refuse`.

## Running it (eval harness — to be built next)
A harness will load this file, run each question through `RagPipeline.ask()` (applying `filters`
where present), and:
1. log every result to `logs/queries.jsonl` + `data/rag_logs.db` (same as normal use),
2. score retrieval (hit-rate / MRR / nDCG) from `expected_source` vs retrieved ranks,
3. score answers with RAGAS (faithfulness, answer_correctness, context precision/recall) — RAGAS
   can run fully offline here using the local Ollama LLM as judge and bge-m3 for embeddings.

Everything the harness needs (ground truth, relevant sections, filters, expected behavior) is
already in `golden_qa.json`.
