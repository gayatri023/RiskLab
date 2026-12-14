.PHONY: install test lint experiments quick
install:
	pip install -e ".[dev]"
test:
	pytest
lint:
	ruff check src tests experiments
quick:      ## experiments 1-4 only (~1 minute)
	cd experiments && python run_sensitivity.py
experiments: ## everything (~1 hour on one core)
	cd experiments && ./run_all.sh
