#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# myRAG one-command deploy: build → start → pull LLM → ingest → index.
# Idempotent — safe to re-run (skips work already done). Run from the my_rag/ dir.
#   ./bootstrap.sh
# Prerequisites: Docker + Compose v2, NVIDIA driver + Container Toolkit (see DOCKER.md).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MYRAG_LLM:-llama3.2:3b}"
QDRANT_URL="http://localhost:6333"
APP_URL="http://localhost:8000"

say() { printf "\n\033[1;36m==>\033[0m %s\n" "$*"; }

# 0 ── prerequisites
command -v docker >/dev/null || { echo "Docker is not installed."; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Docker Compose v2 is required."; exit 1; }
if ! docker info 2>/dev/null | grep -qi "nvidia"; then
  echo "⚠️  NVIDIA runtime not detected in Docker. GPU won't work until the NVIDIA"
  echo "    Container Toolkit is installed (see DOCKER.md). Continuing anyway…"
fi

# 1 ── build + start
say "Building images (first build is slow — torch + deps)…"
docker compose build
say "Starting services (qdrant · ollama · app)…"
docker compose up -d

# 2 ── wait for qdrant
say "Waiting for Qdrant…"
until curl -sf "$QDRANT_URL/readyz" >/dev/null 2>&1 || curl -sf "$QDRANT_URL/" >/dev/null 2>&1; do
  sleep 2
done
echo "   Qdrant is up."

# 3 ── wait for ollama, then ensure the model is pulled
say "Waiting for Ollama…"
until docker compose exec -T ollama ollama list >/dev/null 2>&1; do sleep 2; done
if docker compose exec -T ollama ollama list 2>/dev/null | grep -q "$MODEL"; then
  echo "   LLM '$MODEL' already present."
else
  say "Pulling LLM '$MODEL' (one time, persists in a volume)…"
  docker compose exec -T ollama ollama pull "$MODEL"
fi

# 4 ── ingest + index (skip if the collection already has vectors)
POINTS=$(curl -s "$QDRANT_URL/collections/myrag" 2>/dev/null || true)
POINTS=$(printf '%s' "$POINTS" | grep -o '"points_count":[0-9]*' | grep -o '[0-9]*' | head -1 || true)
POINTS=${POINTS:-0}
if [ "$POINTS" -gt 0 ]; then
  say "Index already has $POINTS vectors — skipping ingest/index."
  echo "   To add new PDFs later:  docker compose exec app python scripts/ingest.py && ... index.py"
else
  say "Ingesting PDFs (Docling → chunk → dedup)…"
  docker compose exec -T app python scripts/ingest.py
  say "Indexing chunks (embed → Qdrant)…"
  docker compose exec -T app python scripts/index.py
fi

say "Done ✅"
echo "   App:            $APP_URL"
echo "   Qdrant board:   $QDRANT_URL/dashboard"
echo "   Logs:           docker compose logs -f app"
