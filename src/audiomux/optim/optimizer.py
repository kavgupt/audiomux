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
