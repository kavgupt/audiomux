from pathlib import Path

import numpy as np

from audiomux.audioio.wav import read_wav, write_wav
from audiomux.utils import make_rng


def test_wav_roundtrip(tmp_path: Path) -> None:
    rng = make_rng(0)
    waveform = rng.uniform(-0.8, 0.8, size=1600)
    path = tmp_path / "signal.wav"
    write_wav(path, waveform, sample_rate=16000)
    recovered, sample_rate = read_wav(path)
    assert sample_rate == 16000
    assert recovered.shape == waveform.shape
    assert np.max(np.abs(recovered - waveform)) < 1e-3


def test_wav_clips_out_of_range(tmp_path: Path) -> None:
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([2.0, -2.0, 0.0]), sample_rate=8000)
    recovered, sample_rate = read_wav(path)
    assert sample_rate == 8000
    assert recovered.max() <= 1.0
    assert recovered.min() >= -1.0
