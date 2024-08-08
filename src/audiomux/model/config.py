"""Model hyper-parameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for :class:`~audiomux.model.transformer.TransformerDecoder`.

    Attributes:
        vocab_size: Number of distinct tokens, including reserved task tokens.
        n_layer: Number of transformer blocks.
        n_head: Number of attention heads. Must divide ``d_model``.
        d_model: Residual-stream width.
        d_ff: Hidden width of the position-wise feed-forward network.
        max_seq_len: Longest context the model is built to handle.
    """

    vocab_size: int
    n_layer: int = 2
    n_head: int = 2
    d_model: int = 32
    d_ff: int = 64
    max_seq_len: int = 128

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head
