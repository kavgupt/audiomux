"""Causal multi-head self-attention.

Operates on a single sequence of shape ``(seq_len, d_model)``. Batching is
handled one sequence at a time by the training loop, which keeps every backward
pass a plain 2-D affair that is easy to gradient-check.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from audiomux._typing import Array
from audiomux.model.functional import softmax
from audiomux.model.layers import Linear, Module


@lru_cache(maxsize=None)
def _causal_bias(seq_len: int) -> Array:
    mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    bias: Array = np.where(mask, -np.inf, 0.0)
    bias.setflags(write=False)
    return bias


class CausalSelfAttention(Module):
    """Multi-head self-attention with a causal mask."""

    def __init__(self, d_model: int, n_head: int, rng: np.random.Generator) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = self.register("qkv", Linear(d_model, 3 * d_model, rng))
        self.proj = self.register("proj", Linear(d_model, d_model, rng))
        self._cache: tuple[Array, Array, Array, Array, float] | None = None

    def _split_heads(self, x: Array) -> Array:
        seq_len = x.shape[0]
        out: Array = x.reshape(seq_len, self.n_head, self.d_head).transpose(1, 0, 2)
        return out

    def _merge_heads(self, x: Array) -> Array:
        seq_len = x.shape[1]
        out: Array = x.transpose(1, 0, 2).reshape(seq_len, self.n_head * self.d_head)
        return out

    def forward(self, x: Array) -> Array:
        seq_len = x.shape[0]
        qkv = self.qkv.forward(x)
        q, k, v = np.split(qkv, 3, axis=-1)
        qh = self._split_heads(q)
        kh = self._split_heads(k)
        vh = self._split_heads(v)
        scale = 1.0 / math.sqrt(self.d_head)
        scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale
        scores = scores + _causal_bias(seq_len)
        attn = softmax(scores, axis=-1)
        context = np.matmul(attn, vh)
        merged = self._merge_heads(context)
        self._cache = (qh, kh, vh, attn, scale)
        out: Array = self.proj.forward(merged)
        return out

    def backward(self, dout: Array) -> Array:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        qh, kh, vh, attn, scale = self._cache
        d_merged = self.proj.backward(dout)
        d_context = self._split_heads(d_merged)
        # context = attn @ vh
        d_attn = np.matmul(d_context, vh.transpose(0, 2, 1))
        d_vh = np.matmul(attn.transpose(0, 2, 1), d_context)
        # attn = softmax(scores): jacobian-vector product over the last axis.
        d_scores = attn * (d_attn - np.sum(d_attn * attn, axis=-1, keepdims=True))
        # masked entries have attn == 0, so their d_scores is already 0.
        d_pre = d_scores * scale
        d_qh = np.matmul(d_pre, kh)
        d_kh = np.matmul(d_pre.transpose(0, 2, 1), qh)
        d_qkv = np.concatenate(
            [self._merge_heads(d_qh), self._merge_heads(d_kh), self._merge_heads(d_vh)],
            axis=-1,
        )
        dx: Array = self.qkv.backward(d_qkv)
        return dx
