.PHONY: install test lint baselines clean

install:
	pip install -e ".[dev,drift]"

test:
	pytest -q

lint:
	ruff check src scripts tests

baselines:
	python scripts/run_baselines.py --dataset elliptic

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
