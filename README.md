# audiomux

[![CI](https://github.com/kavgupt/audiomux/actions/workflows/ci.yml/badge.svg)](https://github.com/kavgupt/audiomux/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

**One decoder-only model for many audio tasks.**

Instead of shipping a separate network for denoising, another for separation and
a third for generation, `audiomux` trains a single autoregressive decoder over
discrete audio tokens and picks the behaviour with a *task token*. Same weights,
different leading token.

It is a small, dependency-light reference implementation — pure NumPy, with the
forward *and* backward passes written by hand and checked against finite
differences. There is no PyTorch, no CUDA and nothing to download.

## How it works

```
waveform ──▶ mu-law ──▶ frames ──▶ VQ codebook ──▶ tokens
                                                      │
        [task token] + tokens ──▶ shared decoder ──▶ next tokens ──▶ waveform
```

1. A classical codec (mu-law companding + k-means vector quantization) turns a
   waveform into a short sequence of discrete tokens.
2. The first `num_tasks` token ids are reserved as task markers; audio tokens
   are shifted above them.
3. A causal transformer decoder predicts the next token. Prepending
   `enhance`, `separate` or `generate` conditions the shared weights.

## Install

```bash
pip install audiomux
```

or from source:

```bash
git clone https://github.com/kavgupt/audiomux
cd audiomux
uv sync --extra dev
```

## Quickstart

```python
from audiomux import AudioTokenizer, MultiTaskModel
from audiomux.data.synthetic import sine_wave

# 1. Fit the codec on some audio.
tokenizer = AudioTokenizer(num_codes=128, seed=0)
tokenizer.fit(sine_wave(220.0, duration=0.5), n_iter=20)

# 2. Build the shared multitask model (vocab is derived from the tokenizer).
model = MultiTaskModel.build(tokenizer, n_layer=2, n_head=2, d_model=64, d_ff=128)

# 3. Run any task through the same weights.
audio = model.generate("generate", num_tokens=32)
```

See [`examples/`](examples/) for runnable scripts and [`docs/`](docs/) for the
architecture, usage guide and design notes.

## Scope and honesty

This is a from-scratch reference implementation meant to make the *idea* of a
unified, task-conditioned audio model easy to read and reproduce. The shipped
demos train on toy synthetic signals, so the audio quality is not the point —
the plumbing, the maths and the reproducibility are.

## Development

```bash
uv sync --extra dev
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

Every layer's backward pass is checked against finite differences, so the test
suite doubles as the correctness proof. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
