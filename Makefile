.PHONY: all help build package wheels docs docs_all lint typecheck doccheck test check

all: help

help:
	@echo "Available targets:"
	@echo "  build              - Install the package locally (editable)"
	@echo "  package            - Build the sdist and wheel distributions"
	@echo "  wheels             - Bundle on-device zero-* and compiler wheels into docs/_static"
	@echo "  docs               - Build only the homepage for fast iteration"
	@echo "  docs_all           - Build the full documentation (incl. operators reference)"
	@echo "  lint               - Run ruff, lint_typing.py, and lint_architecture.py"
	@echo "  typecheck          - Run mypy --strict across src, scripts, docs, tests, typings"
	@echo "  doccheck           - Run 100% interrogate and check_docstrings.py gates"
	@echo "  test               - Run the full test suite with 100% line, branch, and function coverage"
	@echo "  check              - Execute lint, typecheck, doccheck, and test gates"

PYTHON ?= $(shell test -f .venv/bin/python && echo "uv run --all-extras python" || echo python3)

build:
	uv pip install -e .

package:
	uv build

wheels:
	uv build --wheel
	$(PYTHON) -c "from pathlib import Path; from ml_switcheroo.sphinx_ext.hooks import bundle_on_device_wheels; bundle_on_device_wheels(Path('.').resolve(), Path('docs/_static').resolve())"

docs:
	$(PYTHON) scripts/build_docs.py

docs_all:
	BUILD_ALL_DOCS=1 $(PYTHON) scripts/build_docs.py --build-all

lint:
	uvx ruff check src scripts docs tests typings
	uvx ruff format --check src scripts docs tests typings
	uv run --all-extras python scripts/lint_typing.py src scripts docs tests typings
	uv run --all-extras python scripts/lint_architecture.py src scripts
	uv run --all-extras python scripts/check_frontend.py

typecheck:
	uv run --all-extras mypy --strict src scripts docs tests typings
	uv run --all-extras mypy --python-version 3.10 --strict src scripts docs tests typings

doccheck:
	uv run --all-extras interrogate -c pyproject.toml --fail-under=100 -vv src scripts docs tests
	uv run --all-extras python scripts/check_docstrings.py src scripts docs tests typings

test:
	uv run --all-extras pytest -n auto --cov=src --cov=scripts --cov=docs --cov-branch --cov-fail-under=100 --cov-report=json --cov-report=term-missing:skip-covered -W error::DeprecationWarning tests
	uv run --all-extras python scripts/check_function_coverage.py --json-file coverage.json

check: lint typecheck doccheck test
