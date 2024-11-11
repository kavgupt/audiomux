import numpy as np

from audiomux.model.functional import gelu, gelu_grad, log_softmax, softmax
from audiomux.utils import make_rng


def test_softmax_sums_to_one() -> None:
    rng = make_rng(0)
    x = rng.standard_normal((4, 7))
    p = softmax(x, axis=-1)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(p > 0.0)


def test_log_softmax_matches_log_of_softmax() -> None:
    rng = make_rng(1)
    x = rng.standard_normal((3, 5))
    assert np.allclose(log_softmax(x), np.log(softmax(x)))


def test_gelu_endpoints() -> None:
    assert abs(gelu(np.array([0.0]))[0]) < 1e-12
    assert abs(gelu(np.array([10.0]))[0] - 10.0) < 1e-3


def test_gelu_grad_matches_finite_difference() -> None:
    rng = make_rng(2)
    x = rng.standard_normal(20)
    eps = 1e-6
    numerical = (gelu(x + eps) - gelu(x - eps)) / (2.0 * eps)
    assert np.allclose(gelu_grad(x), numerical, atol=1e-5)
