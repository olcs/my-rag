# myRAG application image — FastAPI + Vue SPA + embedder + reranker (GPU-capable).
# torch's PyPI wheel bundles CUDA, so no CUDA base image is needed; GPU access comes
# from the host's NVIDIA Container Toolkit at run time (see docker-compose.yml / DOCKER.md).

# ── Stage 1: build the Vue frontend (Node only needed at build time) ──────────────────
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ── Stage 2: Python runtime — serves the API + the built SPA ───────────────────────────
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

# System libraries Docling / PDF / image processing need.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 poppler-utils curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (cached layer — only re-runs when requirements change).
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code.
COPY myrag/ ./myrag/
COPY api.py .
COPY scripts/ ./scripts/
COPY evals/ ./evals/
COPY --from=frontend /frontend/dist ./frontend/dist

# Non-root user; writable state dirs (these are mounted as volumes at run time).
RUN useradd -m appuser \
    && mkdir -p /app/data /app/logs /models \
    && chown -R appuser:appuser /app /models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD curl -sf http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
