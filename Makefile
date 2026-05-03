.PHONY: install dev test lint clean ingest run

# ── Setup ────────────────────────────────────────────────────────────────────
install:
	pip install -e .

dev:
	pip install -e ".[dev]"

# ── Testing ──────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

test-cov:
	pytest tests/ --cov=rag_bot --cov-report=html

# ── Code Quality ─────────────────────────────────────────────────────────────
lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

# ── Run ──────────────────────────────────────────────────────────────────────
ingest:
	python scripts/ingest.py $(ARGS)

run:
	streamlit run scripts/app.py

# ── Docker ───────────────────────────────────────────────────────────────────
docker-build:
	docker build -t rag-bot .

docker-run:
	docker run --env-file .env -p 8501:8501 rag-bot

# ── Cleanup ──────────────────────────────────────────────────────────────────
clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
