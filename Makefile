# myRAG — convenience commands. Run from the my_rag/ directory.
.PHONY: deploy up down build logs shell ingest index eval reset

deploy:   ## one-command deploy: build, start, pull LLM, ingest, index
	./bootstrap.sh

build:    ## build the app image
	docker compose build

up:       ## start all services in the background
	docker compose up -d

down:     ## stop services (keeps data volumes)
	docker compose down

reset:    ## stop AND delete all data volumes (fresh start)
	docker compose down -v

logs:     ## follow the app logs
	docker compose logs -f app

shell:    ## open a shell in the app container
	docker compose exec app bash

ingest:   ## (re)ingest PDFs from the mounted data dir
	docker compose exec app python scripts/ingest.py

index:    ## (re)build the vector index
	docker compose exec app python scripts/index.py

eval:     ## run the retrieval + answer-match eval (no RAGAS)
	docker compose exec app python evals/run_eval.py --no-ragas
