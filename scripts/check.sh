#!/usr/bin/env bash
# Run the same checks CI runs, in the same order.
set -euo pipefail

echo "==> ruff check"
ruff check .

echo "==> ruff format --check"
ruff format --check .

echo "==> mypy"
mypy

echo "==> pytest"
pytest -q

echo "All checks passed."
