SHELL := /bin/bash
.DEFAULT_GOAL := help
.PHONY: help lint test eval eval-fast ragas api frontend build clean

help: ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

lint: ## Ruff, same scope as CI
	ruff check src tests eval alembic

test: ## Fast tests with the local coverage gate
	pytest tests/ -v -m "not slow" --cov=src --cov-report=term-missing --cov-fail-under=70

# ---------------------------------------------------------------------------
# Quality gates. Local-only by decision (issue #110): both need API keys.
# Do not wire these into CI — CI runs `lint` and `test` only.
# ---------------------------------------------------------------------------

eval: ## Full Ragas metrics (Gemini judge; split large sets with --offset/--limit)
	python3 eval/eval_runner.py

eval-fast: ## Citation gates only — skips the Ragas run
	@python3 eval/verify_eval.py

ragas: eval ## Alias for eval

api: ## Run the FastAPI server on :8001
	uvicorn src.api.app:app --host 0.0.0.0 --port 8001

frontend: ## Run the Vite dev server on :5173
	cd frontend && npm run dev

build: ## Production frontend build
	cd frontend && npm run build

clean: ## Remove caches and coverage output
	rm -rf .pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +