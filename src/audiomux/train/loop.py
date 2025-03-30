"""Training loop and evaluation for the shared decoder."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from audiomux._typing import IntArray
from audiomux.model.functional import cross_entropy
from audiomux.model.transformer import TransformerDecoder
from audiomux.optim import Adam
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


def clip_grad_norm(model: TransformerDecoder, max_norm: float) -> float:
    """Rescale gradients in place so their global L2 norm is at most ``max_norm``.

    Returns the pre-clip norm.
    """
    total_sq = 0.0
    for _, _, grad in model.named_parameters():
        total_sq += float(np.sum(grad * grad))
    norm = float(np.sqrt(total_sq))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for _, _, grad in model.named_parameters():
            grad *= scale
    return norm


def train(
    model: TransformerDecoder,
    sequences: Sequence[IntArray],
    epochs: int = 5,
    lr: float = 1e-2,
    batch_size: int = 8,
    rng: np.random.Generator | None = None,
    grad_clip: float | None = 1.0,
) -> list[float]:
    """Train ``model`` with next-token prediction and return per-epoch loss."""
    rng = rng or make_rng()
    optimizer = Adam(model.named_parameters(), lr=lr)
    history: list[float] = []
    for _ in range(epochs):
        total_loss = 0.0
        seen = 0
        for batch in iter_minibatches(sequences, batch_size, rng):
            model.zero_grad()
            for seq in batch:
                logits = model.forward(seq[:-1])
                loss, d_logits = cross_entropy(logits, seq[1:])
                model.backward(d_logits)
                total_loss += loss
                seen += 1
            inv_batch = 1.0 / len(batch)
            for _, _, grad in model.named_parameters():
                grad *= inv_batch
            if grad_clip is not None:
                clip_grad_norm(model, grad_clip)
            optimizer.step()
        history.append(total_loss / seen)
    return history


def evaluate(model: TransformerDecoder, sequences: Sequence[IntArray]) -> float:
    """Return the mean next-token cross-entropy over ``sequences``."""
    total = 0.0
    for seq in sequences:
        loss, _ = cross_entropy(model.forward(seq[:-1]), seq[1:])
        total += loss
    return total / len(sequences)
