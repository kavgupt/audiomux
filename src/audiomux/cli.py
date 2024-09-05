"""Command line interface for audiomux."""

from __future__ import annotations

import argparse

from audiomux import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiomux",
        description="One decoder-only model for many audio tasks.",
    )
    parser.add_subparsers(dest="command")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Subcommands are wired up in later commits; for now just report version.
    _ = args
    print(f"audiomux {__version__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
