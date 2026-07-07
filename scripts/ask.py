"""
CLI for the RAG pipeline.

  python scripts/ask.py "what command clones the disk?"
  python scripts/ask.py "microphone cable part number" --top-k 3

Prints the grounded answer, then the sources it used. Every call is also logged to
logs/queries.jsonl.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myrag.pipeline import RagPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="the question to ask")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=20)
    ap.add_argument("--min-score", type=float, default=0.0)
    args = ap.parse_args()

    pipe = RagPipeline()
    res = pipe.ask(args.query, top_k=args.top_k, candidates=args.candidates,
                   min_score=args.min_score)

    print("\n" + "=" * 80)
    print(f"Q: {res['query']}")
    print("=" * 80)
    print(f"\n{res['answer']}\n")
    print(f"[{res['timing']['total_s']}s  ·  model {res['model']}  ·  "
          f"{res['n_hits']} chunks from: {', '.join(res['sources']) or 'none'}]")
    print("\n--- retrieved context (reasoning) ---")
    for i, h in enumerate(res["hits"], 1):
        print(f"[{i}] {h['source']} | {h['section']} | score={h['score']} | {h['sensitivity']}")
        print(f"    {h['text'][:180].strip().replace(chr(10),' ')}")


if __name__ == "__main__":
    main()
