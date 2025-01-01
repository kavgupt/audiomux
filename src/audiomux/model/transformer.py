"""The decoder-only transformer that every task shares.

Built from the gradient-checked pieces in :mod:`audiomux.model.layers` and
:mod:`audiomux.model.attention`, wired together with pre-norm residual blocks.
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array, IntArray
from audiomux.model.attention import CausalSelfAttention
from audiomux.model.config import ModelConfig
from audiomux.model.functional import gelu, gelu_grad
from audiomux.model.layers import Embedding, LayerNorm, Linear, Module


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


class TransformerDecoder(Module):
    """A stack of causal blocks over token + position embeddings."""

    def __init__(self, config: ModelConfig, rng: np.random.Generator) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = self.register("tok_emb", Embedding(config.vocab_size, config.d_model, rng))
        self.pos_emb = self.register("pos_emb", Embedding(config.max_seq_len, config.d_model, rng))
        self.blocks = [
            self.register(f"block{i}", Block(config, rng)) for i in range(config.n_layer)
        ]
        self.ln_f = self.register("ln_f", LayerNorm(config.d_model))
        self.head = self.register(
            "head", Linear(config.d_model, config.vocab_size, rng, bias=False)
        )
        self._positions: IntArray | None = None

    def forward(self, idx: IntArray) -> Array:
        tokens = np.asarray(idx, dtype=np.int64)
        seq_len = int(tokens.shape[0])
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len")
        positions = np.arange(seq_len, dtype=np.int64)
        self._positions = positions
        x = self.tok_emb.forward(tokens) + self.pos_emb.forward(positions)
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        logits: Array = self.head.forward(x)
        return logits

    def backward(self, d_logits: Array) -> None:
        dx = self.head.backward(d_logits)
        dx = self.ln_f.backward(dx)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        # The residual stream is the sum of the two embeddings, so the same
        # upstream gradient flows into both.
        self.tok_emb.backward(dx)
        self.pos_emb.backward(dx)

    def num_parameters(self) -> int:
        """Total number of scalar parameters in the model."""
        return int(sum(param.size for _, param, _ in self.named_parameters()))

    def state_dict(self) -> dict[str, Array]:
        """Return a name -> array snapshot of all parameters."""
        return {name: param.copy() for name, param, _ in self.named_parameters()}

    def load_state_dict(self, state: dict[str, Array]) -> None:
        """Copy parameters from ``state`` into this model in place."""
        for name, param, _ in self.named_parameters():
            if name not in state:
                raise KeyError(f"missing parameter {name!r} in state dict")
            param[...] = state[name]
