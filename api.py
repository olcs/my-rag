"""
myRAG FastAPI backend — JSON API over the same RagPipeline the old Streamlit UI used
(myrag/pipeline.py), plus static hosting for the built Vue SPA (frontend/dist).

Replaces app.py (Streamlit) as the served interface. app.py is kept in the repo for
reference but is no longer built into the image / run.

Run directly:
  RERANK_DEVICE=cuda uvicorn api:app --host 0.0.0.0 --port 8000

Endpoints:
  GET  /api/health              liveness + indexed point count
  GET  /api/meta                LLM model, rerank device, indexed point count
  GET  /api/documents           {source: {product, doc_type, vendor, category}} for every indexed doc
  POST /api/ask                 {question, category?} -> full RagPipeline.ask() result (incl. db_id, timing)
  POST /api/documents/upload    multipart PDF + metadata -> ingest + index live
  POST /api/feedback            {query_id, vote, comment?} -> attach like/dislike to a logged answer
  GET  /api/history?limit=100   recent logged queries (+ feedback)
  GET  /api/stats               aggregate dashboard numbers (incl. likes/dislikes)
"""
from __future__ import annotations
import json
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

# Laptop-safe default: the Ollama LLM sits on the GPU, so the reranker must be on CPU
# unless the operator overrides (docker-compose sets RERANK_DEVICE=cuda for the A4000).
os.environ.setdefault("RERANK_DEVICE", "cpu")
if os.environ["RERANK_DEVICE"] == "cpu":
    os.environ.setdefault("RERANK_MAX_LEN", "256")

from myrag.pipeline import RagPipeline
from myrag import db

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
FRONTEND_DIST = os.path.join(ROOT, "frontend", "dist")

pipe: RagPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe
    pipe = RagPipeline()   # one-time model load (embedder + reranker + LLM client), same
                           # cost as Streamlit's st.cache_resource, paid once at startup
    yield


app = FastAPI(title="myRAG API", lifespan=lifespan)

# LAN/office use behind no auth layer — tighten allow_origins if this ever leaves the
# office network or gets a real auth story.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── schemas ──────────────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str
    category: Optional[str] = None


class FeedbackRequest(BaseModel):
    query_id: int
    vote: str                       # "like" | "dislike"
    comment: Optional[str] = None


# ── routes ───────────────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "indexed_points": pipe.retriever.store.count()}


@app.get("/api/meta")
def meta():
    return {
        "llm": pipe.generator.model,
        "rerank_device": os.environ["RERANK_DEVICE"],
        "indexed_points": pipe.retriever.store.count(),
    }


@app.get("/api/documents")
def documents():
    return pipe.retriever.store.distinct_docs()


@app.post("/api/ask")
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "question is required")
    where = {"category": req.category} if req.category else None
    return pipe.ask(req.question, where=where)


@app.post("/api/ask/stream")
def ask_stream(req: AskRequest):
    """SSE variant of /api/ask — first token reaches the browser in <1s instead of the
    user staring at a spinner for the whole generation. Events:
      meta  → {sources, n_hits, gated, top_score, retrieve_s}  (right after retrieval)
      token → {t}                                              (one per LLM token)
      done  → the full /api/ask result dict (db_id, hits, timing — for feedback/details)
    """
    if not req.question.strip():
        raise HTTPException(400, "question is required")
    where = {"category": req.category} if req.category else None

    def gen():
        try:
            for ev, data in pipe.ask_stream(req.question, where=where):
                payload = data if isinstance(data, dict) else {"t": data}
                yield f"event: {ev}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as e:  # surface the error as an SSE event, not a dropped socket
            yield f"event: error\ndata: {json.dumps({'detail': f'{type(e).__name__}: {e}'})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile,
    vendor: str = Form("unknown"),
    product: str = Form("unknown"),
    doc_type: str = Form("manual"),
    department: str = Form("engineering"),
    sensitivity: str = Form("internal"),
    category: str = Form("it_general"),
):
    os.makedirs(DATA, exist_ok=True)
    # basename only — a crafted filename like "../../etc/x.pdf" must not escape data/
    safe_name = os.path.basename(file.filename or "upload.pdf")
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(400, "only PDF files are supported")
    dest = os.path.join(DATA, safe_name)
    with open(dest, "wb") as f:
        f.write(await file.read())
    profile = {"vendor": vendor, "product": product, "doc_type": doc_type,
               "department": department, "sensitivity": sensitivity, "category": category}
    try:
        return pipe.add_document(dest, profile)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if req.vote not in ("like", "dislike"):
        raise HTTPException(400, "vote must be 'like' or 'dislike'")
    db.log_feedback(req.query_id, req.vote, req.comment)
    return {"ok": True}


@app.get("/api/history")
def history(limit: int = 100):
    return db.recent(limit)


@app.get("/api/stats")
def stats():
    return db.stats()


# ── serve the built Vue SPA (single container, no CORS needed in production) ───────────
if os.path.isdir(FRONTEND_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))
