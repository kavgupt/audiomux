"""Training loop and evaluation for the shared decoder."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from audiomux._typing import IntArray
from audiomux.utils import make_rng


def iter_minibatches(
    sequences: Sequence[IntArray],
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
) -> Iterator[list[IntArray]]:
    """Yield lists of ``batch_size`` sequences, optionally shuffled each epoch.

    Sequences may have different lengths; the loop processes them one at a time
    and accumulates gradients, so no padding is required.
    """
    order = np.arange(len(sequences))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        yield [sequences[int(i)] for i in chunk]
