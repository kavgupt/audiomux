"""Neural network layers with explicit forward and backward passes.

Each layer keeps its parameters in ``params`` and their gradients in ``grads``,
both keyed by name. ``backward`` accumulates into ``grads`` *in place* so a whole
model can share a single ``zero_grad`` and one optimizer step.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TypeVar

import numpy as np

from audiomux._typing import Array, IntArray

ModuleT = TypeVar("ModuleT", bound="Module")


class Module:
    """Base class holding parameters, gradients and child modules."""

    def __init__(self) -> None:
        self.params: dict[str, Array] = {}
        self.grads: dict[str, Array] = {}
        self._children: dict[str, Module] = {}

    def register(self, name: str, child: ModuleT) -> ModuleT:
        """Register a child module so its parameters are discoverable."""
        self._children[name] = child
        return child

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Array, Array]]:
        """Yield ``(name, param, grad)`` for this module and its children."""
        for key, value in self.params.items():
            yield f"{prefix}{key}", value, self.grads[key]
        for name, child in self._children.items():
            yield from child.named_parameters(f"{prefix}{name}.")

    def zero_grad(self) -> None:
        for _, _, grad in self.named_parameters():
            grad.fill(0.0)


class Linear(Module):
    """A dense affine layer ``y = x @ W + b``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator,
        bias: bool = True,
    ) -> None:
        super().__init__()
        scale = 1.0 / math.sqrt(in_features)
        self.params["W"] = rng.standard_normal((in_features, out_features)) * scale
        self.grads["W"] = np.zeros((in_features, out_features), dtype=np.float64)
        self.use_bias = bias
        if bias:
            self.params["b"] = np.zeros(out_features, dtype=np.float64)
            self.grads["b"] = np.zeros(out_features, dtype=np.float64)
        self._x: Array | None = None

    def forward(self, x: Array) -> Array:
        self._x = x
        out: Array = x @ self.params["W"]
        if self.use_bias:
            out = out + self.params["b"]
        return out

    def backward(self, dout: Array) -> Array:
        if self._x is None:
            raise RuntimeError("backward called before forward")
        flat_x = self._x.reshape(-1, self._x.shape[-1])
        flat_d = dout.reshape(-1, dout.shape[-1])
        self.grads["W"] += flat_x.T @ flat_d
        if self.use_bias:
            self.grads["b"] += flat_d.sum(axis=0)
        dx: Array = dout @ self.params["W"].T
        return dx


class LayerNorm(Module):
    """Layer normalization over the last axis."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.params["gamma"] = np.ones(dim, dtype=np.float64)
        self.grads["gamma"] = np.zeros(dim, dtype=np.float64)
        self.params["beta"] = np.zeros(dim, dtype=np.float64)
        self.grads["beta"] = np.zeros(dim, dtype=np.float64)
        self._cache: tuple[Array, Array] | None = None

    def forward(self, x: Array) -> Array:
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = np.mean(centered**2, axis=-1, keepdims=True)
        std = np.sqrt(variance + self.eps)
        normed = centered / std
        self._cache = (normed, std)
        out: Array = self.params["gamma"] * normed + self.params["beta"]
        return out

    def backward(self, dout: Array) -> Array:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        normed, std = self._cache
        flat_d = dout.reshape(-1, dout.shape[-1])
        flat_n = normed.reshape(-1, normed.shape[-1])
        self.grads["gamma"] += np.sum(flat_d * flat_n, axis=0)
        self.grads["beta"] += np.sum(flat_d, axis=0)
        d_normed = dout * self.params["gamma"]
        mean_d = d_normed.mean(axis=-1, keepdims=True)
        mean_dn = (d_normed * normed).mean(axis=-1, keepdims=True)
        dx: Array = (d_normed - mean_d - normed * mean_dn) / std
        return dx


class Embedding(Module):
    """A lookup table mapping integer ids to dense vectors."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        rng: np.random.Generator,
        scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.params["weight"] = rng.standard_normal((num_embeddings, dim)) * scale
        self.grads["weight"] = np.zeros((num_embeddings, dim), dtype=np.float64)
        self._idx: IntArray | None = None

    def forward(self, idx: IntArray) -> Array:
        self._idx = np.asarray(idx, dtype=np.int64)
        out: Array = self.params["weight"][self._idx]
        return out

    def backward(self, dout: Array) -> None:
        if self._idx is None:
            raise RuntimeError("backward called before forward")
        np.add.at(self.grads["weight"], self._idx, dout)
