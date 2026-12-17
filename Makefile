.PHONY: install install-dev install-notebooks format lint lint-check type-check test test-cov test-examples clean build deps-update deps-sync quality style fixup venv venv-recreate setup-dev docker-build-gpu docker-build-cpu docker-build docker-run-gpu docker-run-cpu ci-quality ci-test execute-notebook execute-all-notebooks
# Use stage 0 container pip constraints (only if file exists)
CONSTRAINT_FILE := /etc/pip/constraint.txt
CONSTRAINTS := $(if $(wildcard $(CONSTRAINT_FILE)),--constraint $(CONSTRAINT_FILE),)

export PYTHONPATH = src
check_dirs := examples tests src utils
# inside the containers UV_PROJECT_ENVIRONMENT points at .venv-container
VENV_DIR := $(or $(UV_PROJECT_ENVIRONMENT),.venv)
VENV_PY := $(VENV_DIR)/bin/python
UV := $(shell which uv)
# Find Python 3.12+ (prefer conda, then /usr/local, then system)
PYTHON := $(shell \
	for cmd in /opt/conda/bin/python3 /usr/local/bin/python /usr/bin/python3; do \
		if [ -x "$$cmd" ] && $$cmd --version 2>/dev/null | grep -qE "3\.(1[2-9]|[2-9][0-9])"; then \
			echo $$cmd; \
			exit 0; \
		fi; \
	done; \
	command -v python3.13 2>/dev/null || command -v python3.12 2>/dev/null || echo python3)

# Create venv with access to system packages (from stage 0 container)
$(VENV_DIR)/bin/activate:
	rm -rf $(VENV_DIR)
	$(UV) venv $(VENV_DIR) --python $(PYTHON) --system-site-packages

venv: $(VENV_DIR)/bin/activate

# Installation targets
# The install targets install the versions in uv.lock. --inexact leaves other
# packages you installed in place.
install: venv
	$(UV) sync --frozen --inexact --no-dev

install-dev: venv
	$(UV) sync --frozen --inexact


# Development workflow targets
format: venv
	$(VENV_DIR)/bin/ruff format $(check_dirs)

lint: venv
	$(VENV_DIR)/bin/ruff check $(check_dirs) --fix

lint-check: venv
	$(VENV_DIR)/bin/ruff check $(check_dirs)

type-check: venv
	$(VENV_DIR)/bin/mypy src/eng_ai_agents

# Combined quality checks
quality: lint-check type-check
	@echo "All quality checks passed!"

# Quick style fix
style: format lint
	@echo "Code formatting and linting completed!"

# Quick fix for modified files only
fixup: venv
	$(eval modified_py_files := $(shell $(VENV_PY) utils/get_modified_files.py $(check_dirs) 2>/dev/null || echo ""))
	@if test -n "$(modified_py_files)"; then \
		echo "Checking/fixing $(modified_py_files)"; \
		$(VENV_DIR)/bin/ruff check $(modified_py_files) --fix; \
		$(VENV_DIR)/bin/ruff format $(modified_py_files); \
		$(VENV_DIR)/bin/mypy $(modified_py_files) || true; \
	else \
		echo "No library .py files were modified"; \
	fi

# Testing targets
test:
	$(UV) run pytest

test-cov:
	$(UV) run pytest --cov=eng_ai_agents --cov-report=html --cov-report=term

test-examples:
	$(UV) run pytest examples/

# Dependency management
# Move uv.lock to the newest allowed versions, then run make deps-sync
deps-update:
	$(UV) lock --upgrade

deps-sync: venv
	$(UV) sync --frozen --inexact

deps-table-update: venv
	$(VENV_PY) utils/update_dependency_table.py

# Build and release targets
clean:
	rm -rf dist/
	rm -rf build/
	rm -rf *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

build: clean
	$(UV) build

build-install: build
	$(UV) pip install dist/*.whl $(CONSTRAINTS)

# Utility targets
venv-recreate:
	rm -rf $(VENV_DIR)
	$(MAKE) venv


# Docker targets
docker-build-gpu:
	docker compose build torch.dev.gpu

docker-build-cpu:
	docker compose build torch.dev.cpu

docker-build: docker-build-gpu docker-build-cpu

docker-run-gpu:
	docker compose run --rm torch.dev.gpu bash

docker-run-cpu:
	docker compose run --rm torch.dev.cpu bash

# Development setup
setup-dev: install-dev
	$(VENV_DIR)/bin/pre-commit install
	@echo "Development environment setup complete!"

# CI/CD helpers
ci-quality: lint-check type-check
ci-test: test-cov

start:
	$(MAKE) venv-recreate
	$(MAKE) deps-sync
	$(VENV_PY) -m ipykernel install --user --name python3 --display-name "Python 3 (eng-ai-agents)"
	@echo "To activate the virtual environment, run: source $(VENV_DIR)/bin/activate"

# Install the notebook dependencies from uv.lock and register the kernel.
# --frozen keeps every container on the locked versions; --inexact leaves other
# packages you installed in place.
install-notebooks: venv
	$(UV) sync --frozen --inexact --no-dev --extra notebooks
	$(VENV_PY) -m ipykernel install --user --name python3 --display-name "Python 3 (eng-ai-agents)"

# Notebook execution targets
execute-notebook:
ifndef NOTEBOOK
	@echo "Error: NOTEBOOK parameter is required"
	@echo "Usage: make execute-notebook NOTEBOOK=<notebook-path>"
	@echo "Example: make execute-notebook NOTEBOOK=transfer-learning/transfer_learning_tutorial.ipynb"
	@exit 1
endif
	@echo "Getting environment for notebook: $(NOTEBOOK)"
	$(eval ENV := $(shell python3 scripts/get_notebook_environment.py $(NOTEBOOK)))
	@echo "Environment: $(ENV)"
	@if [ "$(ENV)" = "colab" ]; then \
		echo ""; \
		echo "═══════════════════════════════════════════════════════════════"; \
		echo "  This notebook requires Google Colab"; \
		echo "═══════════════════════════════════════════════════════════════"; \
		echo ""; \
		echo "This notebook uses Colab-specific features and cannot be"; \
		echo "executed locally. Please run it in Google Colab instead."; \
		echo ""; \
		echo "  Notebook: $(NOTEBOOK)"; \
		echo ""; \
		echo "  Open in Colab:"; \
		echo "   https://colab.research.google.com/github/pantelis/eng-ai-agents/blob/main/notebooks/$(NOTEBOOK)"; \
		echo ""; \
		echo "Manual steps:"; \
		echo "  1. Click the link above to open in Colab"; \
		echo "  2. Run all cells in Colab"; \
		echo "  3. Download any generated artifacts manually"; \
		echo ""; \
		echo "═══════════════════════════════════════════════════════════════"; \
	elif echo "$(ENV)" | grep -q "nerfstudio\|gsplat"; then \
		echo "Executing notebook in pre-built Docker environment: $(ENV)"; \
		docker compose run --rm $(ENV) bash -c \
			"python3 scripts/execute_notebook.py $(NOTEBOOK)"; \
		echo "Done: Notebook execution complete"; \
	else \
		echo "Executing notebook in Docker environment: $(ENV)"; \
		docker compose run --rm $(ENV) bash -c \
			"make install-notebooks && python scripts/execute_notebook.py $(NOTEBOOK)"; \
		echo "Done: Notebook execution complete"; \
	fi

execute-all-notebooks:
	@echo "Executing all notebooks from registry..."
	docker compose run --rm $(or $(ENV),torch.dev.gpu) bash -c \
		"make install-notebooks && python scripts/execute_all_notebooks.py"

