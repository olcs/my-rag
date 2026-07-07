"""
Evaluation harness — runs a golden set through the pipeline and scores it.

  python evals/run_eval.py                              # default golden set
  python evals/run_eval.py --golden evals/golden_qa_vhm.json
  python evals/run_eval.py --limit 5 --no-ragas

Three families of metrics:
  * RETRIEVAL (ranx, no LLM): hit_rate@k, ndcg@2/@4, mrr — did we fetch + rank the right chunks.
  * ANSWER-MATCH (deterministic, no LLM): does the generated answer contain the ground-truth
    facts (numbers, codes)? A judge-free "did it say the right thing" check.
  * BEHAVIOR: refusal / routing correctness.
  * (optional) RAGAS answer metrics via local Ollama judge — heavy, off by default on laptop.

Run against the Qdrant SERVER (QDRANT_URL) so it works while the app is open.
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.pipeline import RagPipeline
from myrag.core.generate import REFUSAL

GOLDEN = os.path.join(ROOT, "evals", "golden_qa.json")
PROC = os.path.join(ROOT, "data", "processed")


def _source_to_chunk_ids() -> dict:
    """{source_filename: {chunk_id, ...}} over the whole corpus — the qrels ground truth."""
    m: dict = {}
    for f in glob.glob(os.path.join(PROC, "*", "chunks.json")):
        for c in json.load(open(f)):
            if c["metadata"].get("embed"):
                m.setdefault(c["metadata"]["source"], set()).add(c["id"])
    return m


def _match(answer: str, ground_truth: str):
    """Fraction of the ground truth's DISTINCTIVE tokens (things with a digit: numbers,
    codes, part-nos) that appear in the answer. None if the truth has no hard tokens."""
    toks = {w.strip(".,:;()").lower() for w in ground_truth.split()
            if any(ch.isdigit() for ch in w) and len(w.strip(".,:;()")) >= 2}
    if not toks:
        return None
    a = answer.lower()
    return round(sum(1 for t in toks if t in a) / len(toks), 3)


def _refused(ans: str) -> bool:
    return REFUSAL.lower() in (ans or "").lower()


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def run(limit, use_ragas, golden_path=GOLDEN):
    gold = json.load(open(golden_path))
    questions = gold["questions"][:limit] if limit else gold["questions"]
    src2ids = _source_to_chunk_ids()

    pipe = RagPipeline()
    records, qrels, run_dict = [], {}, {}
    print(f"\nRunning {len(questions)} questions from {os.path.basename(golden_path)}...\n", flush=True)

    for q in questions:
        f = q.get("filters") or {}
        r = pipe.ask(q["question"], where=f.get("where"), exclude=f.get("exclude"))
        hits = r["hits"]
        srcs = [h["source"] for h in hits]
        exp = q["expected_source"]
        refused = bool(r.get("gated")) or _refused(r["answer"])
        # Answer-match is only reliable for exact_value questions (the number/code IS the
        # answer). For prose/factual answers a digit-match misfires, so we skip it there.
        match = _match(r["answer"], q["ground_truth"]) if q["type"] == "exact_value" else None

        # ranx qrels/run (answerable questions with a known source)
        if exp and exp in src2ids:
            qrels[q["id"]] = {cid: 1 for cid in src2ids[exp]}
            run_dict[q["id"]] = {h["id"]: max(float(h["score"]), 1e-6) for h in hits} or {"_none": 0.0}

        records.append({
            "id": q["id"], "type": q["type"], "difficulty": q.get("difficulty"),
            "expected_behavior": q["expected_behavior"], "expected_source": exp,
            "question": q["question"], "answer": r["answer"], "refused": refused,
            "match": match, "routing_ok": (srcs[0] == exp) if (exp and srcs) else None,
            "behavior_ok": refused == (q["expected_behavior"] == "refuse"),
            "retrieved_sources": srcs, "ground_truth": q["ground_truth"],
        })
        mk = "✅" if records[-1]["behavior_ok"] else "❌"
        print(f"{mk} [{q.get('difficulty','-'):<12}|{q['type']:<12}] match={match} route={records[-1]['routing_ok']}  {q['id']}", flush=True)

    # ── RETRIEVAL metrics via ranx ──────────────────────────────────────────────────
    retrieval = {}
    if qrels:
        from ranx import Qrels, Run, evaluate
        retrieval = {k: round(float(v), 3) for k, v in
                     evaluate(Qrels(qrels), Run(run_dict),
                              ["hit_rate@1", "hit_rate@2", "ndcg@2", "ndcg@4", "mrr"]).items()}

    answerable = [x for x in records if x["expected_behavior"] == "answer"]
    metrics = {
        "n_questions": len(records),
        "retrieval_ranx": retrieval,
        "exact_value_match_avg": _mean([x["match"] for x in answerable if x["match"] is not None]),
        "exact_value_match_pass_rate": _mean([1.0 if x["match"] >= 0.5 else 0.0
                                              for x in answerable if x["match"] is not None]),
        "routing_accuracy": _mean([x["routing_ok"] for x in answerable]),
        "behavior_accuracy": _mean([x["behavior_ok"] for x in records]),
    }

    ragas_scores = None
    if use_ragas:
        try:
            ragas_scores = run_ragas([x for x in answerable if not x["refused"]])
        except Exception as e:
            ragas_scores = {"error": f"{type(e).__name__}: {e}"}

    print("\n" + "=" * 60)
    for k, v in metrics.items():
        print(f"  {k:<24} {v}")
    if ragas_scores:
        print("  RAGAS:", ragas_scores)

    out = os.path.join(ROOT, "evals", f"results_{datetime.now():%Y%m%d_%H%M%S}.json")
    json.dump({"golden": os.path.basename(golden_path), "metrics": metrics,
               "ragas": ragas_scores, "records": records}, open(out, "w"),
              ensure_ascii=False, indent=2)
    print(f"\nsaved → {out}\nEVAL_DONE")


def run_ragas(records):
    import types
    _m = types.ModuleType("langchain_community.chat_models.vertexai")
    _m.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules.setdefault("langchain_community.chat_models.vertexai", _m)
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics import Faithfulness, AnswerCorrectness
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    llm = LangchainLLMWrapper(ChatOllama(model=os.environ.get("MYRAG_LLM", "llama3.2:3b"), temperature=0))
    emb = LangchainEmbeddingsWrapper(OllamaEmbeddings(model="nomic-embed-text"))
    ds = EvaluationDataset(samples=[SingleTurnSample(
        user_input=r["question"], response=r["answer"],
        retrieved_contexts=[r["ground_truth"]], reference=r["ground_truth"]) for r in records])
    return dict(evaluate(dataset=ds, metrics=[Faithfulness(llm=llm), AnswerCorrectness(llm=llm, embeddings=emb)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--golden", default=GOLDEN)
    args = ap.parse_args()
    run(args.limit, use_ragas=not args.no_ragas, golden_path=args.golden)
