"""Deterministic RNG helpers.

Everything random in audiomux flows through :func:`make_rng` so that a single
seed reproduces a whole run -- tokenizer codebook init, weight init and
sampling included.
"""

from __future__ import annotations

import numpy as np


def make_rng(seed: int | None = None) -> np.random.Generator:
    """Return a NumPy :class:`~numpy.random.Generator`.

    Args:
        seed: Optional integer seed. ``None`` draws fresh entropy from the OS.
    """
    return np.random.default_rng(seed)
