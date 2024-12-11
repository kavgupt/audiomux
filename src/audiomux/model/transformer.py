"""The decoder-only transformer that every task shares.

Built from the gradient-checked pieces in :mod:`audiomux.model.layers` and
:mod:`audiomux.model.attention`, wired together with pre-norm residual blocks.
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array
from audiomux.model.attention import CausalSelfAttention
from audiomux.model.config import ModelConfig
from audiomux.model.functional import gelu, gelu_grad
from audiomux.model.layers import LayerNorm, Linear, Module


class MLP(Module):
    """Position-wise feed-forward network with a GELU non-linearity."""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.fc = self.register("fc", Linear(d_model, d_ff, rng))
        self.proj = self.register("proj", Linear(d_ff, d_model, rng))
        self._pre: Array | None = None

    def forward(self, x: Array) -> Array:
        pre = self.fc.forward(x)
        self._pre = pre
        out: Array = self.proj.forward(gelu(pre))
        return out

    def backward(self, dout: Array) -> Array:
        if self._pre is None:
            raise RuntimeError("backward called before forward")
        d_hidden = self.proj.backward(dout)
        d_pre = d_hidden * gelu_grad(self._pre)
        dx: Array = self.fc.backward(d_pre)
        return dx


class Block(Module):
    """A pre-norm transformer block: attention then MLP, both residual."""

    def __init__(self, config: ModelConfig, rng: np.random.Generator) -> None:
        super().__init__()
        self.ln1 = self.register("ln1", LayerNorm(config.d_model))
        self.attn = self.register("attn", CausalSelfAttention(config.d_model, config.n_head, rng))
        self.ln2 = self.register("ln2", LayerNorm(config.d_model))
        self.mlp = self.register("mlp", MLP(config.d_model, config.d_ff, rng))

    def forward(self, x: Array) -> Array:
        x = x + self.attn.forward(self.ln1.forward(x))
        out: Array = x + self.mlp.forward(self.ln2.forward(x))
        return out

    def backward(self, dout: Array) -> Array:
        d_after_attn = dout + self.ln2.backward(self.mlp.backward(dout))
        dx: Array = d_after_attn + self.ln1.backward(self.attn.backward(d_after_attn))
        return dx
