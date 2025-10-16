PYTHON ?= python
PIP ?= pip

.PHONY: install format lint test download_data fetch_prose run-ais eval-metrics precommit hooks

install:
	$(PIP) install -r requirements.txt

format:
	$(PYTHON) -m black src tests

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest

download_data:
	$(PYTHON) scripts/download_data.py

fetch_prose:
	$(PYTHON) scripts/fetch_prose.py

run-ais:
	PYTHONPATH=. $(PYTHON) -m src.runners.run_ais

eval-metrics:
	PYTHONPATH=. $(PYTHON) -m src.runners.eval_metrics

run-pipeline:
	PYTHONPATH=. $(PYTHON) -m src.runners.run_ais
	PYTHONPATH=. $(PYTHON) -m src.runners.eval_metrics

precommit:
	pre-commit run --all-files

hooks:
	pre-commit install
