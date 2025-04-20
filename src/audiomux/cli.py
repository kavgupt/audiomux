"""Command line interface for audiomux."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

import numpy as np

from audiomux import __version__
from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import make_task_dataset, sine_wave
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.tasks.registry import TaskRegistry
from audiomux.train.loop import train
from audiomux.utils import make_rng


def _cmd_info(args: argparse.Namespace) -> int:
    print(f"audiomux {__version__}")
    print("one decoder-only model for many audio tasks")
    return 0


def _cmd_tokenize(args: argparse.Namespace) -> int:
    wave = sine_wave(args.freq, duration=args.duration)
    tokenizer = AudioTokenizer(num_codes=args.codes, seed=0)
    tokenizer.fit(wave, n_iter=15)
    tokens = tokenizer.encode(wave)
    reconstruction = tokenizer.decode(tokens, length=len(wave))
    mse = float(np.mean((reconstruction - wave) ** 2))
    print(f"tokens={len(tokens)} vocab={tokenizer.vocab_size} mse={mse:.6f}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    tokenizer = AudioTokenizer(num_codes=args.codes, seed=0)
    tokenizer.fit(sine_wave(args.freq, duration=0.5), n_iter=15)
    model = MultiTaskModel.build(
        tokenizer,
        rng=make_rng(args.seed),
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
        max_seq_len=128,
    )
    wave = model.generate(
        args.task,
        num_tokens=args.tokens,
        rng=make_rng(args.seed),
        temperature=args.temperature,
        top_k=args.top_k,
    )
    rms = float(np.sqrt(np.mean(wave**2)))
    print(f"task={args.task} samples={len(wave)} rms={rms:.4f}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    tokenizer = AudioTokenizer(num_codes=args.codes, sample_rate=8000, seed=0)
    tokenizer.fit(sine_wave(8.0, duration=0.2, sample_rate=8000), n_iter=5)
    registry = TaskRegistry()
    model = MultiTaskModel.build(
        tokenizer,
        registry,
        make_rng(args.seed),
        n_layer=1,
        n_head=2,
        d_model=16,
        d_ff=32,
        max_seq_len=64,
    )
    data = make_task_dataset(
        "generate", tokenizer, registry, make_rng(args.seed + 1), num_sequences=16, duration=0.05
    )
    history = train(model.model, data, epochs=args.epochs, lr=0.02, batch_size=4, rng=make_rng(2))
    print(f"epochs={args.epochs} loss_start={history[0]:.4f} loss_end={history[-1]:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiomux",
        description="One decoder-only model for many audio tasks.",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Print version and a one-line description.")

    tokenize = sub.add_parser("tokenize", help="Tokenize a tone and report reconstruction error.")
    tokenize.add_argument("--freq", type=float, default=220.0)
    tokenize.add_argument("--duration", type=float, default=0.5)
    tokenize.add_argument("--codes", type=int, default=64)

    generate = sub.add_parser("generate", help="Generate audio tokens for a task.")
    generate.add_argument("--task", default="generate")
    generate.add_argument("--tokens", type=int, default=32)
    generate.add_argument("--freq", type=float, default=220.0)
    generate.add_argument("--codes", type=int, default=64)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-k", dest="top_k", type=int, default=None)

    trainer = sub.add_parser("train", help="Train the shared decoder on synthetic data.")
    trainer.add_argument("--epochs", type=int, default=5)
    trainer.add_argument("--codes", type=int, default=16)
    trainer.add_argument("--seed", type=int, default=0)

    return parser


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "info": _cmd_info,
    "tokenize": _cmd_tokenize,
    "generate": _cmd_generate,
    "train": _cmd_train,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 2
    return _HANDLERS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
