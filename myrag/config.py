"""
Central configuration — ONE source of truth for the whole app.

Every tunable is read from an environment variable with a sensible default, so the
same code runs on the laptop and in Docker/on the A4000 with nothing changed but env.
A local `.env` file (see .env.example) is loaded automatically if python-dotenv is present.

Import this everywhere instead of scattering os.getenv() / hardcoded constants:
    from myrag import config
    model = config.LLM_MODEL
"""
from __future__ import annotations
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    # Load .env from the project root (my_rag/) if it exists. Real env vars still win.
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# ── Paths ─────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent              # .../my_rag
DATA_DIR = Path(os.getenv("MYRAG_DATA_DIR", str(ROOT.parent / "data")))     # source PDFs
PROCESSED_DIR = Path(os.getenv("MYRAG_PROCESSED_DIR", str(ROOT / "data" / "processed")))
QDRANT_PATH = Path(os.getenv("MYRAG_QDRANT_PATH", str(ROOT / "data" / "qdrant")))  # embedded mode only
DB_PATH = Path(os.getenv("MYRAG_DB_PATH", str(ROOT / "data" / "rag_logs.db")))
LOG_DIR = Path(os.getenv("MYRAG_LOG_DIR", str(ROOT / "logs")))
QUERY_LOG = LOG_DIR / "queries.jsonl"

# ── Models ────────────────────────────────────────────────────────────────────────
EMBED_MODEL = os.getenv("MYRAG_EMBED_MODEL", "BAAI/bge-m3")
EMBED_FALLBACK = os.getenv("MYRAG_EMBED_FALLBACK", "BAAI/bge-large-en-v1.5")
EMBED_DIM = _int("MYRAG_EMBED_DIM", 1024)
RERANK_MODEL = os.getenv("MYRAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
LLM_MODEL = os.getenv("MYRAG_LLM", "llama3.2:3b")
# LLM context window (num_ctx). 8192 is a safe default for small GPUs; the A4000
# docker-compose config bumps this to 16384 — with TOP_K=5 chunks x CHUNK_MAX_TOKENS=1024
# (~5k tokens) plus system prompt/persona/history, 16384 leaves comfortable headroom
# for growth (higher TOP_K, longer chunks) while the KV cache (~2.1GB at fp16 for an 8B
# model) still fits well within VRAM alongside the embedder+reranker (~4.5GB).
LLM_CTX = _int("MYRAG_LLM_CTX", 8192)
CHUNK_MAX_TOKENS = _int("MYRAG_CHUNK_MAX_TOKENS", 1024)

# ── Devices / performance ───────────────────────────────────────────────────────────
# RERANK_DEVICE: "cuda" | "cpu" | "" (auto). On the 8GB laptop the LLM holds the GPU, so
# the reranker goes to CPU; on the 16GB A4000 set it to cuda.
RERANK_DEVICE = os.getenv("RERANK_DEVICE", "").strip()
RERANK_MAX_LEN = _int("RERANK_MAX_LEN", 512)

# ── Retrieval / generation params ───────────────────────────────────────────────────
CANDIDATES = _int("MYRAG_CANDIDATES", 12)          # chunks reranked per query
TOP_K = _int("MYRAG_TOP_K", 5)                      # chunks kept after rerank
MIN_RELEVANCE = _float("MYRAG_MIN_RELEVANCE", 0.45)  # relevance gate; below → refuse, no LLM
CACHE_TTL = _int("MYRAG_CACHE_TTL", 300)           # answer cache lifetime (seconds)
TEMPERATURE = _float("MYRAG_TEMPERATURE", 0.0)

# ── Services ────────────────────────────────────────────────────────────────────────
# QDRANT_URL set → Qdrant SERVER (Docker); empty → embedded on-disk (single process).
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "myrag")
# The `ollama` client reads OLLAMA_HOST from the environment itself; we surface it here
# for documentation and so config is the single place operators look.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "").strip()   # e.g. http://ollama:11434 in Docker
