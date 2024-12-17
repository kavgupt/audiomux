"""Numeric building blocks: activations and their gradients.

Everything here is written so the gradient functions can be checked against
finite differences, which is what the tests do.
"""

from __future__ import annotations

import math

import numpy as np

from audiomux._typing import Array, ArrayLike, IntArray

_GELU_C = math.sqrt(2.0 / math.pi)


def softmax(x: ArrayLike, axis: int = -1) -> Array:
    a = np.asarray(x, dtype=np.float64)
    shifted = a - np.max(a, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    out: Array = exp / np.sum(exp, axis=axis, keepdims=True)
    return out


def log_softmax(x: ArrayLike, axis: int = -1) -> Array:
    a = np.asarray(x, dtype=np.float64)
    shifted = a - np.max(a, axis=axis, keepdims=True)
    out: Array = shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return out


def gelu(x: ArrayLike) -> Array:
    """Tanh approximation of the Gaussian Error Linear Unit."""
    a = np.asarray(x, dtype=np.float64)
    inner = _GELU_C * (a + 0.044715 * a**3)
    out: Array = 0.5 * a * (1.0 + np.tanh(inner))
    return out


def gelu_grad(x: ArrayLike) -> Array:
    """Elementwise derivative of :func:`gelu`."""
    a = np.asarray(x, dtype=np.float64)
    inner = _GELU_C * (a + 0.044715 * a**3)
    tanh_inner = np.tanh(inner)
    d_inner = _GELU_C * (1.0 + 3.0 * 0.044715 * a**2)
    sech2 = 1.0 - tanh_inner**2
    out: Array = 0.5 * (1.0 + tanh_inner) + 0.5 * a * sech2 * d_inner
    return out


def cross_entropy(logits: Array, targets: IntArray) -> tuple[float, Array]:
    """Mean token-level cross-entropy and its gradient w.r.t. the logits.

    Args:
        logits: ``(seq_len, vocab)`` unnormalised scores.
        targets: ``(seq_len,)`` integer class ids.

    Returns:
        A ``(loss, d_logits)`` pair, where ``d_logits`` has the same shape as
        ``logits`` and is already averaged over the sequence.
    """
    seq_len = logits.shape[0]
    rows = np.arange(seq_len)
    log_probs = log_softmax(logits, axis=-1)
    loss = float(-np.mean(log_probs[rows, targets]))
    d_logits: Array = np.exp(log_probs)
    d_logits[rows, targets] -= 1.0
    d_logits /= seq_len
    return loss, d_logits
