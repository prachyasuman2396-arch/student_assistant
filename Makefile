.PHONY: up down dev-services migrate models test test-integration lint lock eval eval-record eval-live ingest

up:
	docker compose up --build -d

down:
	docker compose down

dev-services:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait db redis

migrate:
	alembic upgrade head

# Download the embedding and reranker weights (~4.3 GB) into the Hugging Face cache.
# The API loads them at startup; integration retrieval tests need them.
models:
	.venv/bin/python -c "from huggingface_hub import snapshot_download as d; from app.core.config import settings as s; [d(m, ignore_patterns=['onnx/*', 'imgs/*', '*.onnx', '*.onnx_data']) for m in (s.EMBED_MODEL, s.RERANK_MODEL)]"

test:
	.venv/bin/pytest -v -m "not integration"

test-integration:
	.venv/bin/pytest -v -m integration --integration

lint:
	.venv/bin/ruff check .
	.venv/bin/mypy app/

lock:
	uv pip compile requirements.txt --universal --python-version 3.12 --no-header -o requirements.lock
	uv pip compile requirements-ingest.txt -c requirements.lock --universal --python-version 3.12 --no-header -o requirements-ingest.lock
	uv pip compile requirements-browser.txt -c requirements.lock --universal --python-version 3.12 --no-header -o requirements-browser.lock
	uv pip compile requirements-dev.txt --universal --python-version 3.12 --no-header -o requirements-dev.lock

# Evaluation (needs dev services, migrated DB and `make models`). See evaluation/README.md.
eval:  ## the CI gate: recorded LLM responses, ci subset
	.venv/bin/python -m evaluation.run_eval --mode replay --subset ci
eval-record:  ## re-record the CI cassette (needs GROQ_API_KEY, optionally GEMINI_API_KEY)
	.venv/bin/python -m evaluation.run_eval --mode record --subset ci
eval-live:  ## full set against live models (nightly)
	.venv/bin/python -m evaluation.run_eval --mode live --subset full

ingest:
	@if [ -z "$(FILE)" ]; then echo "Usage: make ingest FILE=path/to/doc.pdf"; exit 1; fi
	.venv/bin/python -c "import asyncio, sys; from app.documents.triage import PageTriager; res = PageTriager.triage_pdf('$(FILE)'); print(res.model_dump_json(indent=2))"
