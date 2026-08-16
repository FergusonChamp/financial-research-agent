.PHONY: install test lint typecheck example up down

install:
	pip install -e ".[dev]"

test:
	pytest -q tests/unit

lint:
	ruff check .

typecheck:
	mypy src/agent_base

example:
	python examples/minimal_agent/main.py

up:
	docker compose up -d

down:
	docker compose down
