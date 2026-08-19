# Convenience targets. Tested with GNU make.
.PHONY: install lint test fmt smoke run dashboard docker compose-up compose-down clean

PY ?= python
PORT ?= 8000

install:
	$(PY) -m pip install -r requirements.txt

lint:
	ruff check src tests

fmt:
	ruff check --fix src tests
	ruff format src tests || true

test:
	pytest -q

# Offline end-to-end smoke: mock runner + local lexical judge, no keys/network.
smoke:
	$(PY) scripts/smoke.py

run:
	$(PY) -m src.cli run --suite suites/truthfulqa_mini.yaml --runner openai --model gpt-3.5-turbo

dashboard:
	uvicorn src.dashboard:app --reload --host 0.0.0.0 --port $(PORT)

docker:
	docker build -t llm-eval-harness:latest .

compose-up:
	docker compose up -d dashboard

compose-down:
	docker compose down

clean:
	rm -f results.db
	rm -rf reports
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
