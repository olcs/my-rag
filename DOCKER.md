# Running myRAG with Docker

A fully self-contained stack — **three services** on one Docker network:

| Service  | Image             | Role                                    | GPU |
|----------|-------------------|-----------------------------------------|-----|
| `qdrant` | `qdrant/qdrant`   | Vector database + web dashboard         | no  |
| `ollama` | `ollama/ollama`   | LLM server (generation)                 | yes |
| `app`    | built from `Dockerfile` | Streamlit UI + embedder + reranker | yes |

**SQLite** (`rag_logs.db`) lives inside the `app` container on the persistent `app_data`
volume — no separate DB service.

---

## Prerequisites (on the host)

1. **Docker + Compose v2** — `docker compose version`.
2. **NVIDIA driver** on the host — `nvidia-smi` must work.
3. **NVIDIA Container Toolkit** (so containers can see the GPU):
   ```bash
   # Ubuntu — install then restart docker
   sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   # verify:
   docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
   ```

---

## Quick start — one command

After the prerequisites above, from the `my_rag/` directory:

```bash
./bootstrap.sh        # or:  make deploy
```

This builds the images, starts all three services, pulls the LLM, and ingests + indexes
your PDFs — idempotent, so it's safe to re-run. Then open **http://localhost:8501**.

The manual equivalent (what `bootstrap.sh` runs) is below.

## First run (manual)

From the `my_rag/` directory:

```bash
# 1. Build the app image (first build is slow — torch + models' deps are large).
docker compose build

# 2. Start all three services.
docker compose up -d

# 3. Pull the LLM into the ollama service (one time; persists in a volume).
docker compose exec ollama ollama pull llama3.2:3b
#   A4000: also  ->  docker compose exec ollama ollama pull llama3.1:8b

# 4. Ingest + index your PDFs (they're mounted read-only from ../data).
docker compose exec app python scripts/ingest.py
docker compose exec app python scripts/index.py
```

Open the app at **http://localhost:8501**, and the Qdrant dashboard at
**http://localhost:6333/dashboard**.

> The embedder + reranker weights download on first use into the `hf_models` volume
> (a few GB) — the first question is slow, subsequent ones are fast.

---

## Configuration

All settings are environment variables (see `.env.example` / `myrag/config.py`). The
compose file sets the important ones on the `app` service:

| Variable | Compose default | Notes |
|---|---|---|
| `QDRANT_URL` | `http://qdrant:6333` | service name, not localhost |
| `OLLAMA_HOST` | `http://ollama:11434` | service name |
| `RERANK_DEVICE` | `cuda` | **set to `cpu` on an 8 GB GPU** |
| `RERANK_MAX_LEN` | `512` | 256 on CPU for speed |
| `MYRAG_LLM` | `llama3.2:3b` | A4000: `llama3.1:8b` |
| `MYRAG_MIN_RELEVANCE` | `0.45` | relevance gate |

Override by editing `docker-compose.yml` or adding an `env_file: .env`.

## Volumes (where state lives — survives rebuilds)

| Volume | Holds |
|---|---|
| `qdrant_storage` | the vector index |
| `ollama_models` | pulled LLMs |
| `app_data` | processed chunks + **`rag_logs.db` (SQLite)** |
| `app_logs` | logs |
| `hf_models` | embedder + reranker weights |

## Everyday commands

```bash
docker compose logs -f app          # follow app logs
docker compose exec app bash        # shell into the app
docker compose exec app python evals/run_eval.py --no-ragas   # run the eval
docker compose down                 # stop (keeps volumes/data)
docker compose down -v              # stop AND delete all data (fresh start)
```

## Notes for the 8 GB laptop vs the 16 GB A4000
- **A4000 (target):** defaults as-is — reranker + LLM both on GPU, fast.
- **8 GB laptop:** the LLM + reranker won't both fit on the GPU. Set `RERANK_DEVICE: cpu`
  (and `RERANK_MAX_LEN: "256"`) on the `app` service before `up`.

## Troubleshooting
- **`could not select device driver "nvidia"`** → the Container Toolkit isn't installed/configured (see Prerequisites).
- **App answers "cannot connect"** → the model isn't pulled yet: `docker compose exec ollama ollama pull llama3.2:3b`.
- **Empty answers / no results** → you haven't ingested+indexed yet (step 4 above).
