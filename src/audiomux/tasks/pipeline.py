"""The task-conditioned pipeline: one model, many audio tasks.

:class:`MultiTaskModel` glues the codec, the shared decoder and the task
registry together. Every task is the same forward pass; only the leading task
token (and any conditioning audio) changes.
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array
from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.model.config import ModelConfig
from audiomux.model.sampling import sample
from audiomux.model.transformer import TransformerDecoder
from audiomux.tasks.registry import TaskRegistry
from audiomux.utils import make_rng


class MultiTaskModel:
    """A fitted tokenizer, a shared decoder and a task registry."""

    def __init__(
        self,
        tokenizer: AudioTokenizer,
        model: TransformerDecoder,
        registry: TaskRegistry,
    ) -> None:
        expected_vocab = registry.vocab_size(tokenizer.num_codes)
        if model.config.vocab_size != expected_vocab:
            raise ValueError(
                f"model vocab {model.config.vocab_size} != expected {expected_vocab}"
            )
        self.tokenizer = tokenizer
        self.model = model
        self.registry = registry

    @classmethod
    def build(
        cls,
        tokenizer: AudioTokenizer,
        registry: TaskRegistry | None = None,
        rng: np.random.Generator | None = None,
        **model_kwargs: int,
    ) -> MultiTaskModel:
        """Construct a model whose vocab matches ``tokenizer`` and ``registry``."""
        registry = registry or TaskRegistry()
        rng = rng or make_rng()
        config = ModelConfig(vocab_size=registry.vocab_size(tokenizer.num_codes), **model_kwargs)
        model = TransformerDecoder(config, rng)
        return cls(tokenizer, model, registry)

    def _sample_next(
        self,
        seq: list[int],
        rng: np.random.Generator,
        temperature: float,
        top_k: int | None,
    ) -> int:
        window = self.model.config.max_seq_len
        context = np.asarray(seq[-window:], dtype=np.int64)
        logits = self.model.forward(context)
        next_logits: Array = logits[-1].copy()
        # Never emit a task token as audio.
        next_logits[: self.registry.audio_offset] = -np.inf
        return sample(next_logits, rng, temperature=temperature, top_k=top_k)
