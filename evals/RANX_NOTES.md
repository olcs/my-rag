# ranx — note (what it buys us, and status)

`ranx` (https://github.com/AmenRa/ranx) is a fast, standard **Information-Retrieval evaluation
library** (TREC-style, numba-accelerated). It scores the **retrieval half** of the RAG — no LLM,
no GPU — so it's laptop-friendly. Our own `run_eval.py` already computes hand-rolled versions of
some of these; ranx replaces them with **trusted, standard, statistically-rigorous** implementations.

## What we can achieve with ranx

Feed it two things:
- **Qrels** (ground truth): for each golden question, which chunks/docs are *relevant*. We derive this
  from `golden_qa.json` -> `expected_source` (and optionally `reference_section` for chunk-level).
- **Run** (system output): the ranked chunk ids + rerank scores the pipeline returned (now exposed as
  `hit["id"]` in the pipeline result).

Then `ranx.evaluate(qrels, run, metrics)` gives, per your ask (k@2 / k@4 / nDCG etc.):

| Metric | What it tells you |
|---|---|
| `hit_rate@1`, `hit_rate@2`, `hit_rate@k` | did the right doc appear in the top-k? (your "k@2 / k@4") |
| `ndcg@2`, `ndcg@4`, `ndcg@10` | is the right chunk ranked **near the top** (ranking quality) |
| `mrr` | 1 / rank-of-first-relevant — how high the first good chunk sits |
| `map` | mean average precision across relevant chunks |
| `recall@k`, `precision@k` | how much of the relevant set we got, and how clean the top-k is |

Plus the two things a hand-rolled script can't easily do:
- **`ranx.compare(...)`** — run A vs run B with **statistical significance tests** (paired t-test /
  Fisher's), so a change is proven "significantly better," not eyeballed.
- **Report export** (LaTeX / markdown tables) for write-ups.

## How it slots in (retrieval vs answer)
- **ranx = retrieval** ("did we fetch + rank the right chunks?") — the numbers you asked for.
- **Answer quality** ("is the generated text correct?") is a *separate* problem -> deterministic
  assertions (promptfoo) or RAGAS on the A4000. ranx does not judge answer text.

## Status / TODO
- `pip install ranx` **failed on this laptop** (exit 1 — most likely a numba/llvmlite build issue on
  this Python/toolchain). Not integrated yet.
- **Fix on the A4000 server** (or here): retry `pip install ranx`; if numba build fails, install a
  prebuilt `llvmlite`/`numba` wheel first, or use Python 3.11/3.12 where wheels are available.
- Wiring is ready: pipeline results already carry `hit["id"]` + `score`; `golden_qa.json` has
  `expected_source`/`reference_section`. A ~30-line block in `run_eval.py` builds Qrels + Run and
  calls `ranx.evaluate`. Until then, `run_eval.py` computes equivalent metrics itself (hand-rolled
  nDCG/MRR/hit-rate) so we are not blocked.
