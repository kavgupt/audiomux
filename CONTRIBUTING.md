# Contributing

Thanks for taking a look. This is a small project, so the process is light.

## Setup

```bash
uv sync --extra dev
```

## Before you push

Run the same checks CI runs:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

or simply `bash scripts/check.sh` inside the environment.

## Conventions

- **Types everywhere.** `mypy` runs with `disallow_untyped_defs`; new public
  functions need annotations. Intermediate arrays are `float64`.
- **New maths needs a gradient check.** If you add a layer or a loss, add a
  finite-difference test the way `tests/test_layers.py` does. A backward pass
  without a test does not count as done.
- **Keep commits small.** One concern per commit; tests land with the code they
  cover.
- **No new heavy dependencies.** NumPy only for the runtime.

## Pull requests

Fill in the template, describe what changed and why, and make sure CI is green.
Bug reports and feature ideas are welcome via the issue templates.
