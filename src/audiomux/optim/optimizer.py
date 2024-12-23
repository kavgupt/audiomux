"""Optimizers that update parameters in place from their accumulated grads."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from audiomux._typing import Array

NamedParams = Iterable[tuple[str, Array, Array]]


class Optimizer:
    """Base class storing ``(name, param, grad)`` triples."""

    def __init__(self, params: NamedParams) -> None:
        self._params: list[tuple[str, Array, Array]] = list(params)

    def step(self) -> None:  # pragma: no cover - overridden by subclasses
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum."""

    def __init__(self, params: NamedParams, lr: float = 0.1, momentum: float = 0.0) -> None:
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self._velocity = {name: np.zeros_like(param) for name, param, _ in self._params}

    def step(self) -> None:
        for name, param, grad in self._params:
            velocity = self._velocity[name]
            velocity *= self.momentum
            velocity -= self.lr * grad
            param += velocity


class Adam(Optimizer):
    """The Adam optimizer with bias-corrected moment estimates."""

    def __init__(
        self,
        params: NamedParams,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        self._m = {name: np.zeros_like(param) for name, param, _ in self._params}
        self._v = {name: np.zeros_like(param) for name, param, _ in self._params}

    def step(self) -> None:
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for name, param, grad in self._params:
            first = self._m[name]
            second = self._v[name]
            first *= self.beta1
            first += (1.0 - self.beta1) * grad
            second *= self.beta2
            second += (1.0 - self.beta2) * grad * grad
            m_hat = first / bias1
            v_hat = second / bias2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
