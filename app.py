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

DATA = os.path.join(ROOT, "data")

st.set_page_config(page_title="myRAG", layout="wide")


@st.cache_resource(show_spinner="Loading models (embedder + reranker + LLM)…")
def get_pipeline() -> RagPipeline:
    return RagPipeline()


def _dedupe_segments(text: str) -> str:
    """Docling's table-to-text flattening can repeat an identical spanned/merged cell's
    value once per row it covers (e.g. a footnote cell under several columns) — collapse
    immediate duplicate ". "-separated segments for DISPLAY ONLY. The text actually indexed
    and sent to the LLM is untouched, so retrieval accuracy doesn't change."""
    parts = text.split(". ")
    deduped = [p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1]]
    return ". ".join(deduped)


pipe = get_pipeline()

st.title("myRAG — industrial manual assistant")
st.caption(f"reranker device: `{os.environ['RERANK_DEVICE']}`  ·  LLM: `{pipe.generator.model}`  "
           f"·  indexed points: {pipe.retriever.store.count()}")

# ── Category browsing / scoping ─────────────────────────────────────────────────────
# Department-style grouping: "what docs do I have for X" is answered directly from
# indexed metadata (no LLM guessing), and picking a category scopes retrieval to it via
# RagPipeline.ask(where={"category": ...}) so unrelated docs can't surface as noise.
CATEGORIES = {
    "All": None,
    "🤖 Robot & Equipment": "robot",
    "💻 iTips (Taikisha)": "itips",
    "🗂️ IT & General": "it_general",
}
with st.sidebar:
    st.subheader("Category")
    cat_label = st.radio("Scope questions to:", list(CATEGORIES), label_visibility="collapsed")
    category = CATEGORIES[cat_label]

    all_docs = pipe.retriever.store.distinct_docs()
    shown = {s: m for s, m in all_docs.items() if category is None or m.get("category") == category}
    st.caption(f"{len(shown)} document(s) in this category")
    for src, m in sorted(shown.items()):
        st.caption(f"• {src} — {m.get('product') or '?'} ({m.get('doc_type') or 'doc'})")

tab_ask, tab_add, tab_hist = st.tabs([" Ask", " Add documents", " History"])

# ── ASK ────────────────────────────────────────────────────────────────────────────
with tab_ask:
    q = st.text_input("Ask a question about the manuals", placeholder="e.g. what command clones the disk?")
    st.caption("myRAG can make mistakes. Check important info against the source documents.")
    if category:
        st.caption(f"Scoped to category: **{cat_label}** ({len(shown)} doc(s))")

    if st.button("Ask", type="primary") and q.strip():
        where = {"category": category} if category else None
        with st.spinner("Retrieving + generating…"):
            res = pipe.ask(q, where=where)
        st.session_state.last_res = res   # survive the reruns that like/dislike clicks trigger

    # Rendered from session_state (not the `if` block above) so it stays on screen across
    # the reruns that clicking 👍/👎 or submitting a dislike reason cause.
    res = st.session_state.get("last_res")
    if res:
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

        # ── Like / dislike feedback — every vote (and every dislike reason) is written to
        # both SQLite (queries.feedback / .feedback_comment) and logs/queries.jsonl, keyed
        # to this exact answer via its db_id, so it's queryable later for what to fix.
        db_id = res.get("db_id")
        if db_id is not None:
            fb_key = f"fb_{db_id}"
            state = st.session_state.get(fb_key)   # None | "like" | "dislike_pending" | "dislike_done"

            if state is None:
                c1, c2, _ = st.columns([1, 1, 8])
                if c1.button("👍", key=f"like_{db_id}"):
                    db.log_feedback(db_id, "like")
                    st.session_state[fb_key] = "like"
                    st.rerun()
                if c2.button("👎", key=f"dislike_{db_id}"):
                    st.session_state[fb_key] = "dislike_pending"
                    st.rerun()
            elif state == "dislike_pending":
                st.warning("Sorry about that — what's wrong with this answer?")
                reason = st.text_area("What's wrong?", key=f"reason_{db_id}", label_visibility="collapsed",
                                       placeholder="e.g. wrong document, wrong part number, hallucinated, too slow…")
                if st.button("Submit feedback", key=f"submit_{db_id}") and reason.strip():
                    db.log_feedback(db_id, "dislike", reason.strip())
                    st.session_state[fb_key] = "dislike_done"
                    st.rerun()
            elif state == "like":
                st.caption("👍 Thanks for the feedback!")
            elif state == "dislike_done":
                st.caption("👎 Noted — thanks, this has been logged for review.")

        # Retrieved context only makes sense for document questions.
        if res.get("intent", "document") == "document":
            if not res["hits"]:
                st.info("No chunks passed the relevance threshold — nothing was sent to the LLM.")
            else:
                with st.expander(f"🔍 Retrieved context (reasoning) — {len(res['hits'])} chunk(s)"):
                    for i, h in enumerate(res["hits"], 1):
                        st.markdown(f"**[{i}] {h['source']}** — {h['section']}  "
                                    f"·  score {h['score']}  ·  _{h['sensitivity']}_")
                        st.text(_dedupe_segments(h["text"]))
                        if i < len(res["hits"]):
                            st.divider()

# ── ADD DOCUMENTS ────────────────────────────────────────────────────────────────────
with tab_add:
    st.write("Upload a PDF and label it. Labels power security/routing filters and can't "
             "be auto-inferred, so you set them here.")
    up = st.file_uploader("PDF", type=["pdf"])
    c = st.columns(3)
    vendor = c[0].text_input("vendor", "unknown")
    product = c[1].text_input("product", "unknown")
    doc_type = c[2].selectbox("doc_type", ["manual", "spec", "report", "policy", "release_notes"])
    c2 = st.columns(3)
    department = c2[0].selectbox("department", ["engineering", "IT", "operations", "other"])
    sensitivity = c2[1].selectbox("sensitivity", ["internal", "confidential", "public"])
    doc_category = c2[2].selectbox("category", list(CATEGORIES)[1:])  # skip "All"

    if st.button("Ingest + index", type="primary") and up is not None:
        os.makedirs(DATA, exist_ok=True)
        dest = os.path.join(DATA, up.name)
        with open(dest, "wb") as f:
            f.write(up.getbuffer())
        profile = {"vendor": vendor, "product": product, "doc_type": doc_type,
                   "department": department, "sensitivity": sensitivity,
                   "category": CATEGORIES[doc_category]}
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
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("questions asked", s["count"])
    m2.metric("avg response", f"{s['avg_total']}s")
    m3.metric("slowest", f"{s['max_total']}s")
    m4.metric("refused (no answer)", s["refused"])
    m5.metric("👍 liked", s["likes"])
    m6.metric("👎 disliked", s["dislikes"])
    st.caption(f"Full log DB: `data/rag_logs.db` (SQLite) · raw: `logs/queries.jsonl`")

    rows = db.recent(100)
    if not rows:
        st.info("No questions logged yet. Ask something in the Ask tab.")
    else:
        disliked = [r for r in rows if r["feedback"] == "dislike" and r["feedback_comment"]]
        if disliked:
            st.markdown("#### 👎 Reported problems (newest first)")
            for r in disliked:
                with st.expander(f"{r['ts']} — {r['question']}"):
                    st.write(f"**Why:** {r['feedback_comment']}")
                    st.caption(f"answer: {r['answer']}")

        st.markdown("#### All questions")
        st.dataframe(
            [{"time": r["ts"], "question": r["question"],
              "total_s": r["total_s"], "retrieve_s": r["retrieve_s"], "gen_s": r["generate_s"],
              "refused": bool(r["refused"]), "sources": r["sources"],
              "feedback": r["feedback"] or "", "comment": r["feedback_comment"] or ""} for r in rows],
            use_container_width=True, hide_index=True,
        )
