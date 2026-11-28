.DEFAULT_GOAL := help
.PHONY: help install lint format test data train clean

help: ## Show this help
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

install: ## Install the package with development tools into the active environment
	python -m pip install -e ".[dev]"

lint: ## Check code style and common mistakes
	ruff check .
	ruff format --check .

format: ## Apply the code style
	ruff check --fix .
	ruff format .

test: ## Run the test suite with coverage
	python -m pytest --cov

data: ## Summarise the raw data and the train / validation / test periods
	cryptocast data --config configs/default.toml

train: ## Train the reference model and score it against the baselines
	cryptocast train --config configs/default.toml

clean: ## Remove caches and run outputs
	rm -rf runs .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
