"""Splitting a 1-D signal into frames and stitching it back together."""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array


def frame_signal(x: Array, frame_length: int, hop_length: int) -> Array:
    """Slice ``x`` into overlapping frames of ``frame_length`` samples.

    The tail is zero-padded so the frames tile the (padded) signal exactly.
    Returns an array of shape ``(num_frames, frame_length)``.
    """
    signal = np.asarray(x, dtype=np.float64)
    n = int(signal.shape[0])
    if n <= frame_length:
        num_frames = 1
    else:
        num_frames = 1 + int(np.ceil((n - frame_length) / hop_length))
    padded_len = frame_length + (num_frames - 1) * hop_length
    padded = np.pad(signal, (0, padded_len - n))
    frames: Array = np.stack(
        [padded[i * hop_length : i * hop_length + frame_length] for i in range(num_frames)]
    )
    return frames


def overlap_add(frames: Array, hop_length: int, length: int | None = None) -> Array:
    """Reconstruct a signal from frames by averaging the overlapping regions."""
    num_frames, frame_length = frames.shape
    total = frame_length + (num_frames - 1) * hop_length
    out = np.zeros(total, dtype=np.float64)
    counts = np.zeros(total, dtype=np.float64)
    for i in range(num_frames):
        start = i * hop_length
        out[start : start + frame_length] += frames[i]
        counts[start : start + frame_length] += 1.0
    counts[counts == 0.0] = 1.0
    reconstructed: Array = out / counts
    if length is not None:
        reconstructed = reconstructed[:length]
    return reconstructed


def hann_window(n: int, periodic: bool = True) -> Array:
    """Return an ``n``-point Hann window.

    ``periodic=True`` (the default) is the DFT-friendly variant used for
    overlap-add analysis; ``periodic=False`` is the symmetric variant.
    """
    if n <= 0:
        raise ValueError("window length must be positive")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    denom = float(n) if periodic else float(n - 1)
    k = np.arange(n, dtype=np.float64)
    window: Array = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / denom)
    return window


def apply_window(frames: Array, window: Array) -> Array:
    """Multiply every frame by ``window`` (broadcast over the frame axis)."""
    windowed: Array = np.asarray(frames, dtype=np.float64) * window
    return windowed
