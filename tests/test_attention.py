"""Gradient and causality checks for multi-head self-attention."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from audiomux.model.attention import CausalSelfAttention
from audiomux.utils import make_rng

Array = NDArray[np.float64]


def _loss(out: Array, upstream: Array) -> float:
    return float(np.sum(out * upstream))


def _numeric_grad(fn: Callable[[], float], x: Array, eps: float = 1e-6) -> Array:
    grad = np.zeros_like(x)
    flat_x = x.reshape(-1)
    flat_g = grad.reshape(-1)
    for i in range(flat_x.size):
        original = flat_x[i]
        flat_x[i] = original + eps
        plus = fn()
        flat_x[i] = original - eps
        minus = fn()
        flat_x[i] = original
        flat_g[i] = (plus - minus) / (2.0 * eps)
    return grad


def test_attention_input_gradient() -> None:
    rng = make_rng(0)
    attn = CausalSelfAttention(d_model=8, n_head=2, rng=rng)
    x = rng.standard_normal((5, 8))
    upstream = rng.standard_normal((5, 8))

    attn.forward(x)
    attn.zero_grad()
    dx = attn.backward(upstream)

    numerical = _numeric_grad(lambda: _loss(attn.forward(x), upstream), x)
    assert np.allclose(dx, numerical, atol=1e-5)


def test_attention_param_gradients() -> None:
    rng = make_rng(1)
    attn = CausalSelfAttention(d_model=8, n_head=2, rng=rng)
    x = rng.standard_normal((4, 8))
    upstream = rng.standard_normal((4, 8))

    attn.forward(x)
    attn.zero_grad()
    attn.backward(upstream)

    for name in ("W", "b"):
        numerical = _numeric_grad(lambda: _loss(attn.forward(x), upstream), attn.qkv.params[name])
        assert np.allclose(attn.qkv.grads[name], numerical, atol=1e-5)
    numerical_proj = _numeric_grad(lambda: _loss(attn.forward(x), upstream), attn.proj.params["W"])
    assert np.allclose(attn.proj.grads["W"], numerical_proj, atol=1e-5)


def test_attention_is_causal() -> None:
    rng = make_rng(2)
    attn = CausalSelfAttention(d_model=8, n_head=2, rng=rng)
    x = rng.standard_normal((6, 8))
    baseline = attn.forward(x).copy()
    perturbed = x.copy()
    perturbed[4:] += 1.0
    after = attn.forward(perturbed)
    assert np.allclose(baseline[:4], after[:4], atol=1e-9)
