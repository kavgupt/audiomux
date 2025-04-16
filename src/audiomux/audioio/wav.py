"""Read and write mono 16-bit PCM WAV files using only the standard library."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from audiomux._typing import Array, ArrayLike

_INT16_MAX = 32767


def write_wav(path: str | Path, waveform: ArrayLike, sample_rate: int = 16000) -> None:
    """Write ``waveform`` (floats in ``[-1, 1]``) as a mono 16-bit WAV."""
    data = np.clip(np.asarray(waveform, dtype=np.float64), -1.0, 1.0)
    pcm = np.round(data * _INT16_MAX).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[Array, int]:
    """Read a WAV file, returning ``(waveform, sample_rate)``.

    Multi-channel files are down-mixed to mono by averaging the channels.
    """
    with wave.open(str(path), "rb") as handle:
        n_channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    waveform: Array = pcm / _INT16_MAX
    return waveform, sample_rate
