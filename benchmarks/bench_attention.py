"""Rough timing for the attention forward pass at a few sequence lengths.

    python benchmarks/bench_attention.py

Numbers are indicative only -- this is a float64, single-sequence reference
implementation, not a throughput-oriented one.
"""

from __future__ import annotations

import time

from audiomux.model.attention import CausalSelfAttention
from audiomux.utils import make_rng


def bench(seq_len: int, d_model: int, n_head: int, iters: int = 200) -> float:
    rng = make_rng(0)
    attn = CausalSelfAttention(d_model, n_head, rng)
    x = rng.standard_normal((seq_len, d_model))
    start = time.perf_counter()
    for _ in range(iters):
        attn.forward(x)
    return (time.perf_counter() - start) / iters * 1e3


def main() -> None:
    for seq_len in (16, 64, 128):
        ms = bench(seq_len, d_model=64, n_head=4)
        print(f"seq_len={seq_len:4d} d_model=64 heads=4 -> {ms:.3f} ms/forward")


if __name__ == "__main__":
    main()
