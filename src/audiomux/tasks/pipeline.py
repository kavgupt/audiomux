"""The task-conditioned pipeline: one model, many audio tasks.

:class:`MultiTaskModel` glues the codec, the shared decoder and the task
registry together. Every task is the same forward pass; only the leading task
token (and any conditioning audio) changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
            raise ValueError(f"model vocab {model.config.vocab_size} != expected {expected_vocab}")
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

    def generate(
        self,
        task: str,
        num_tokens: int,
        prompt: Array | None = None,
        rng: np.random.Generator | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Array:
        """Autoregressively generate audio for ``task``.

        When ``prompt`` is given it conditions the generation, and only the newly
        generated tokens are decoded back to a waveform.
        """
        rng = rng or make_rng()
        seq: list[int] = [self.registry.token_id(task)]
        if prompt is not None:
            conditioning = self.registry.to_model_tokens(self.tokenizer.encode(prompt))
            seq.extend(int(token) for token in conditioning)
        prefix_len = len(seq)
        for _ in range(num_tokens):
            seq.append(self._sample_next(seq, rng, temperature, top_k))
        generated = np.asarray(seq[prefix_len:], dtype=np.int64)
        return self.tokenizer.decode(self.registry.to_audio_codes(generated))

    def _run_conditioned(
        self,
        task: str,
        source: Array,
        rng: np.random.Generator | None,
        temperature: float,
        top_k: int | None,
    ) -> Array:
        num_tokens = int(self.tokenizer.encode(source).shape[0])
        return self.generate(
            task, num_tokens, prompt=source, rng=rng, temperature=temperature, top_k=top_k
        )

    def enhance(
        self,
        noisy: Array,
        rng: np.random.Generator | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Array:
        """Denoise ``noisy`` by conditioning the shared model on the enhance task."""
        return self._run_conditioned("enhance", noisy, rng, temperature, top_k)

    def separate(
        self,
        mixture: Array,
        rng: np.random.Generator | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Array:
        """Pull one source out of ``mixture`` via the separate task."""
        return self._run_conditioned("separate", mixture, rng, temperature, top_k)

    def save(self, path: str | Path) -> None:
        """Serialize the tokenizer codebook, model weights and task list."""
        meta = {
            "tokenizer": {
                "frame_length": self.tokenizer.frame_length,
                "hop_length": self.tokenizer.hop_length,
                "num_codes": self.tokenizer.num_codes,
                "mu": self.tokenizer.mu,
                "sample_rate": self.tokenizer.sample_rate,
            },
            "model": {
                "vocab_size": self.model.config.vocab_size,
                "n_layer": self.model.config.n_layer,
                "n_head": self.model.config.n_head,
                "d_model": self.model.config.d_model,
                "d_ff": self.model.config.d_ff,
                "max_seq_len": self.model.config.max_seq_len,
            },
            "tasks": list(self.registry.names()),
        }
        payload = {f"model.{name}": param for name, param, _ in self.model.named_parameters()}
        payload["tokenizer.codebook"] = self.tokenizer.codebook
        # dict[str, Any] because np.savez mixes ndarray values with the bool
        # `allow_pickle` keyword, which trips **-unpacking under mypy.
        arrays: dict[str, Any] = dict(payload)
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez(str(path), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> MultiTaskModel:
        """Reconstruct a pipeline previously written by :meth:`save`."""
        data = np.load(str(path))
        meta = json.loads(str(data["meta"]))
        tokenizer = AudioTokenizer(**meta["tokenizer"], seed=0)
        tokenizer.load_codebook(data["tokenizer.codebook"])
        registry = TaskRegistry(meta["tasks"])
        model = TransformerDecoder(ModelConfig(**meta["model"]), make_rng(0))
        prefix = "model."
        model.load_state_dict(
            {key[len(prefix) :]: data[key] for key in data.files if key.startswith(prefix)}
        )
        return cls(tokenizer, model, registry)
