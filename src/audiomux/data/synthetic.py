"""Synthetic audio generators for tests, examples and smoke runs."""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array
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
