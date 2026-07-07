"""
myRAG — simple test UI.

Launch:
  cd my_rag
  RERANK_DEVICE=cpu .venv/bin/streamlit run app.py        # 8GB laptop (LLM holds the GPU)
  RERANK_DEVICE=cuda .venv/bin/streamlit run app.py       # 16GB A4000 server

Tab 1 "Ask"  — question → grounded answer + the exact chunks it used (visible reasoning).
Tab 2 "Add documents" — upload a PDF + its metadata → ingest + index it live, then ask.
Every action is logged to logs/queries.jsonl.
"""
import os
import sys

# Laptop-safe default: the Ollama LLM sits on the GPU, so the reranker must be on CPU
# unless the operator overrides (the 16GB server sets RERANK_DEVICE=cuda).
os.environ.setdefault("RERANK_DEVICE", "cpu")
# On the CPU (8GB laptop) path, shorter rerank length ≈ 2x faster. The A4000/cuda path
# keeps full 512 (GPU is fast regardless). Full chunk text is always returned to the LLM.
if os.environ["RERANK_DEVICE"] == "cpu":
    os.environ.setdefault("RERANK_MAX_LEN", "256")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import streamlit as st

from myrag.pipeline import RagPipeline
from myrag import db

DATA = os.path.join(ROOT, "..", "data")

st.set_page_config(page_title="myRAG", layout="wide")


@st.cache_resource(show_spinner="Loading models (embedder + reranker + LLM)…")
def get_pipeline() -> RagPipeline:
    return RagPipeline()


pipe = get_pipeline()

st.title("myRAG — industrial manual assistant")
st.caption(f"reranker device: `{os.environ['RERANK_DEVICE']}`  ·  LLM: `{pipe.generator.model}`  "
           f"·  indexed points: {pipe.retriever.store.count()}")

tab_ask, tab_add, tab_hist = st.tabs([" Ask", " Add documents", " History"])

# ── ASK ────────────────────────────────────────────────────────────────────────────
with tab_ask:
    q = st.text_input("Ask a question about the manuals", placeholder="e.g. what command clones the disk?")
    st.caption("myRAG can make mistakes. Check important info against the source documents.")

    if st.button("Ask", type="primary") and q.strip():
        with st.spinner("Retrieving + generating…"):
            res = pipe.ask(q)
        st.markdown("### Answer")
        st.markdown(res["answer"])

        badges = f"{res['timing']['total_s']}s"
        if res.get("cached"):
            badges += "  ·  ⚡ cached"
        if res.get("intent") and res["intent"] != "document":
            badges += f"  ·  💬 {res['intent']} (no document lookup)"
        else:
            badges += (f"  (retrieve {res['timing']['retrieve_s']}s + generate {res['timing']['generate_s']}s)"
                       f"  ·  sources: {', '.join(res['sources']) or 'none'}")
        st.caption(badges)

        # Retrieved context only makes sense for document questions.
        if res.get("intent", "document") == "document":
            st.markdown("### Retrieved context (reasoning)")
            if not res["hits"]:
                st.info("No chunks passed the relevance threshold — nothing was sent to the LLM.")
            for i, h in enumerate(res["hits"], 1):
                with st.expander(f"[{i}]  {h['source']}  —  {h['section']}  ·  score {h['score']}  ·  {h['sensitivity']}"):
                    st.text(h["text"])

# ── ADD DOCUMENTS ────────────────────────────────────────────────────────────────────
with tab_add:
    st.write("Upload a PDF and label it. Labels power security/routing filters and can't "
             "be auto-inferred, so you set them here.")
    up = st.file_uploader("PDF", type=["pdf"])
    c = st.columns(3)
    vendor = c[0].text_input("vendor", "unknown")
    product = c[1].text_input("product", "unknown")
    doc_type = c[2].selectbox("doc_type", ["manual", "spec", "report", "policy", "release_notes"])
    c2 = st.columns(2)
    department = c2[0].selectbox("department", ["engineering", "IT", "operations", "other"])
    sensitivity = c2[1].selectbox("sensitivity", ["internal", "confidential", "public"])

    if st.button("Ingest + index", type="primary") and up is not None:
        os.makedirs(DATA, exist_ok=True)
        dest = os.path.join(DATA, up.name)
        with open(dest, "wb") as f:
            f.write(up.getbuffer())
        profile = {"vendor": vendor, "product": product, "doc_type": doc_type,
                   "department": department, "sensitivity": sensitivity}
        with st.spinner(f"Ingesting {up.name} (Docling extract → chunk → embed → index)…"):
            try:
                rec = pipe.add_document(dest, profile)
                if rec.get("skipped") == "duplicate":
                    st.warning(f"⚠️ '{up.name}' is already indexed (same content, sha {rec['doc_sha']}) "
                               f"— discarded, not re-indexed.")
                else:
                    st.success(f"Indexed {rec['indexed_chunks']} chunks from {up.name}. "
                               f"Collection now holds {rec['total_points']} points.")
                st.cache_resource.clear()   # refresh the count on next run
            except Exception as e:
                st.error(f"Ingestion failed: {type(e).__name__}: {e}")

# ── HISTORY / ANALYSIS ───────────────────────────────────────────────────────────────
with tab_hist:
    s = db.stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("questions asked", s["count"])
    m2.metric("avg response", f"{s['avg_total']}s")
    m3.metric("slowest", f"{s['max_total']}s")
    m4.metric("refused (no answer)", s["refused"])
    st.caption(f"Full log DB: `data/rag_logs.db` (SQLite) · raw: `logs/queries.jsonl`")

    rows = db.recent(100)
    if not rows:
        st.info("No questions logged yet. Ask something in the Ask tab.")
    else:
        st.dataframe(
            [{"time": r["ts"], "question": r["question"],
              "total_s": r["total_s"], "retrieve_s": r["retrieve_s"], "gen_s": r["generate_s"],
              "refused": bool(r["refused"]), "sources": r["sources"]} for r in rows],
            use_container_width=True, hide_index=True,
        )
