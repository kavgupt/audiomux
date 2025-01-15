"""Synthetic audio generators for tests, examples and smoke runs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from audiomux._typing import Array, IntArray
from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.tasks.registry import TaskRegistry
from audiomux.utils import make_rng


def sine_wave(
    freq: float,
    duration: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.6,
) -> Array:
    """A pure tone of ``freq`` Hz."""
    n = int(duration * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    wave: Array = amplitude * np.sin(2.0 * np.pi * freq * t)
    return wave


def white_noise(
    duration: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.1,
    rng: np.random.Generator | None = None,
) -> Array:
    """Zero-mean Gaussian noise."""
    n = int(duration * sample_rate)
    generator = rng if rng is not None else make_rng()
    noise: Array = amplitude * generator.standard_normal(n)
    return noise


def noisy_sine(
    freq: float,
    duration: float = 1.0,
    sample_rate: int = 16000,
    noise_level: float = 0.1,
    rng: np.random.Generator | None = None,
) -> tuple[Array, Array]:
    """Return ``(clean, noisy)`` where ``noisy = clean + white_noise``."""
    clean = sine_wave(freq, duration, sample_rate)
    noisy: Array = clean + white_noise(duration, sample_rate, noise_level, rng)
    return clean, noisy


def make_task_dataset(
    task: str,
    tokenizer: AudioTokenizer,
    registry: TaskRegistry,
    rng: np.random.Generator,
    num_sequences: int = 16,
    duration: float = 0.03,
    frequencies: Sequence[float] | None = None,
) -> list[IntArray]:
    """Build task-conditioned token sequences for next-token training.

    Each sequence is ``[task_token, audio_token, ...]`` obtained by tokenizing a
    short tone and shifting its codes up into the model vocabulary.
    """
    task_id = registry.token_id(task)
    freqs = list(frequencies) if frequencies is not None else [4.0, 6.0, 8.0, 11.0, 13.0]
    sequences: list[IntArray] = []
    for _ in range(num_sequences):
        freq = float(rng.choice(freqs))
        wave = sine_wave(freq, duration=duration, sample_rate=tokenizer.sample_rate)
        audio_tokens = registry.to_model_tokens(tokenizer.encode(wave))
        seq: IntArray = np.concatenate([[task_id], audio_tokens]).astype(np.int64)
        sequences.append(seq)
    return sequences
