import numpy as np

from audiomux.optim import SGD, Adam


def _single_param(start: list[float]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    param = np.array(start, dtype=np.float64)
    grad = np.zeros_like(param)
    return [("w", param, grad)]


def test_sgd_minimizes_quadratic() -> None:
    params = _single_param([3.0, -4.0])
    param, grad = params[0][1], params[0][2]
    opt = SGD(params, lr=0.1)
    for _ in range(200):
        grad[...] = 2.0 * param  # gradient of sum(param**2)
        opt.step()
    assert np.allclose(param, 0.0, atol=1e-3)


def test_sgd_momentum_converges() -> None:
    params = _single_param([1.0, 1.0])
    param, grad = params[0][1], params[0][2]
    opt = SGD(params, lr=0.05, momentum=0.9)
    for _ in range(300):
        grad[...] = 2.0 * param
        opt.step()
    assert np.allclose(param, 0.0, atol=1e-2)


def test_adam_minimizes_quadratic() -> None:
    params = _single_param([5.0, 5.0])
    param, grad = params[0][1], params[0][2]
    opt = Adam(params, lr=0.1)
    for _ in range(500):
        grad[...] = 2.0 * param
        opt.step()
    assert np.allclose(param, 0.0, atol=1e-2)
