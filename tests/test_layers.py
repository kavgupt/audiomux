"""Finite-difference gradient checks for the core layers."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from audiomux.model.layers import Embedding, LayerNorm, Linear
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


def test_linear_gradients() -> None:
    rng = make_rng(0)
    layer = Linear(4, 3, rng)
    x = rng.standard_normal((5, 4))
    upstream = rng.standard_normal((5, 3))

    layer.forward(x)
    layer.zero_grad()
    dx = layer.backward(upstream)

    assert np.allclose(dx, _numeric_grad(lambda: _loss(layer.forward(x), upstream), x), atol=1e-5)
    num_w = _numeric_grad(lambda: _loss(layer.forward(x), upstream), layer.params["W"])
    assert np.allclose(layer.grads["W"], num_w, atol=1e-5)
    num_b = _numeric_grad(lambda: _loss(layer.forward(x), upstream), layer.params["b"])
    assert np.allclose(layer.grads["b"], num_b, atol=1e-5)


def test_layernorm_gradients() -> None:
    rng = make_rng(1)
    layer = LayerNorm(6)
    x = rng.standard_normal((4, 6))
    upstream = rng.standard_normal((4, 6))

    layer.forward(x)
    layer.zero_grad()
    dx = layer.backward(upstream)

    assert np.allclose(dx, _numeric_grad(lambda: _loss(layer.forward(x), upstream), x), atol=1e-5)
    num_g = _numeric_grad(lambda: _loss(layer.forward(x), upstream), layer.params["gamma"])
    assert np.allclose(layer.grads["gamma"], num_g, atol=1e-5)
    num_beta = _numeric_grad(lambda: _loss(layer.forward(x), upstream), layer.params["beta"])
    assert np.allclose(layer.grads["beta"], num_beta, atol=1e-5)


def test_embedding_gradients() -> None:
    rng = make_rng(2)
    layer = Embedding(10, 4, rng)
    idx = np.array([1, 3, 3, 7], dtype=np.int64)
    upstream = rng.standard_normal((4, 4))

    layer.forward(idx)
    layer.zero_grad()
    layer.backward(upstream)

    num_w = _numeric_grad(lambda: _loss(layer.forward(idx), upstream), layer.params["weight"])
    assert np.allclose(layer.grads["weight"], num_w, atol=1e-5)
