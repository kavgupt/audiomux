"""Command line interface for audiomux."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np

from audiomux import __version__
from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import sine_wave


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
    return parser


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "info": _cmd_info,
    "tokenize": _cmd_tokenize,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return _HANDLERS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
