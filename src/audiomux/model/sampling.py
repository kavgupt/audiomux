"""Token sampling strategies for autoregressive generation.

All functions operate on a single ``(vocab,)`` logit vector so they compose
cleanly inside the generation loop.
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array
from audiomux.model.functional import softmax


def greedy(logits: Array) -> int:
    """Return the arg-max token."""
    return int(np.argmax(logits))


def apply_temperature(logits: Array, temperature: float) -> Array:
    """Scale logits by ``1 / temperature``."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    out: Array = logits / temperature
    return out


def top_k_filter(logits: Array, k: int) -> Array:
    """Set all but the ``k`` largest logits to ``-inf``."""
    vocab = logits.shape[-1]
    if k <= 0 or k >= vocab:
        return logits
    out = logits.copy()
    threshold = np.sort(out)[-k]
    out[out < threshold] = -np.inf
    return out


def top_p_filter(logits: Array, p: float) -> Array:
    """Nucleus filter: keep the smallest set of tokens with cumulative mass >= p."""
    if not 0.0 < p < 1.0:
        return logits
    order = np.argsort(logits)[::-1]
    ordered = logits[order]
    cumulative = np.cumsum(softmax(ordered))
    keep = cumulative <= p
    keep[0] = True  # always keep the most likely token
    filtered: Array = np.full_like(logits, -np.inf)
    filtered[order[keep]] = ordered[keep]
    return filtered


def sample(
    logits: Array,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> int:
    """Sample a token id from ``logits``.

    ``temperature <= 0`` falls back to greedy decoding. ``top_k`` and ``top_p``
    optionally restrict the candidate set before sampling.
    """
    if temperature <= 0.0:
        return greedy(logits)
    scaled = apply_temperature(logits, temperature)
    if top_k is not None:
        scaled = top_k_filter(scaled, top_k)
    if top_p is not None:
        scaled = top_p_filter(scaled, top_p)
    probs = softmax(scaled)
    return int(rng.choice(probs.shape[-1], p=probs))
