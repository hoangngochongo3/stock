.PHONY: help install install-dev test lint format type-check clean run-train run-predict

help: ## Show this help message
	@echo "Stock Analysis - Development Commands"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies
	pip install -r requirements.txt

install-dev: ## Install development dependencies
	pip install -r requirements-dev.txt

test: ## Run tests
	pytest

test-cov: ## Run tests with coverage
	pytest --cov=src --cov-report=html --cov-report=term

lint: ## Run linters
	flake8 src/ main.py
	pylint src/

format: ## Format code with black and isort
	black src/ main.py
	isort src/ main.py

format-check: ## Check code formatting without making changes
	black --check src/ main.py
	isort --check src/ main.py

type-check: ## Run type checker
	mypy src/

check: format-check lint type-check ## Run all checks

clean: ## Clean generated files
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -r {} +
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf htmlcov
	rm -rf .coverage

clean-all: clean ## Clean all including models and logs
	rm -rf models/*.pkl
	rm -rf logs/*.log
	rm -rf data_cache/*

run-train: ## Train model with default ticker
	python main.py train

run-predict: ## Make prediction with default ticker
	python main.py predict

setup: ## Initial setup (create venv and install deps)
	python3 -m venv venv || python -m venv venv
	@echo "Virtual environment created. Activate it and run 'make install-dev'"
