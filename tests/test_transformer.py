"""End-to-end finite-difference gradient check for the whole decoder."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from audiomux.model.config import ModelConfig
from audiomux.model.functional import cross_entropy
from audiomux.model.transformer import TransformerDecoder
from audiomux.utils import make_rng

Array = NDArray[np.float64]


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


def _tiny_model() -> TransformerDecoder:
    config = ModelConfig(vocab_size=12, n_layer=1, n_head=2, d_model=8, d_ff=16, max_seq_len=16)
    return TransformerDecoder(config, make_rng(0))


def test_decoder_forward_shape() -> None:
    model = _tiny_model()
    logits = model.forward(np.array([1, 2, 3, 4, 5], dtype=np.int64))
    assert logits.shape == (5, 12)


def test_decoder_rejects_long_sequences() -> None:
    model = _tiny_model()
    import pytest

    with pytest.raises(ValueError):
        model.forward(np.zeros(64, dtype=np.int64))


def test_decoder_end_to_end_gradients() -> None:
    model = _tiny_model()
    idx = np.array([1, 4, 2, 7, 3, 0], dtype=np.int64)
    targets = np.array([4, 2, 7, 3, 0, 5], dtype=np.int64)

    def loss_fn() -> float:
        return cross_entropy(model.forward(idx), targets)[0]

    _, d_logits = cross_entropy(model.forward(idx), targets)
    model.zero_grad()
    model.backward(d_logits)

    table = {name: (param, grad) for name, param, grad in model.named_parameters()}
    for name in ["tok_emb.weight", "pos_emb.weight", "ln_f.gamma", "head.W", "block0.mlp.fc.W"]:
        param, grad = table[name]
        numerical = _numeric_grad(loss_fn, param)
        assert np.allclose(grad, numerical, atol=1e-4), name
