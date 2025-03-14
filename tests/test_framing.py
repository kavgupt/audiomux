import numpy as np
import pytest

from audiomux.codec.framing import apply_window, frame_signal, hann_window, overlap_add
from audiomux.utils import make_rng


def test_frame_signal_rejects_bad_lengths() -> None:
    with pytest.raises(ValueError):
        frame_signal(np.zeros(10), 0, 5)
    with pytest.raises(ValueError):
        frame_signal(np.zeros(10), 4, 0)


def test_frame_signal_rejects_empty() -> None:
    with pytest.raises(ValueError):
        frame_signal(np.zeros(0), 4, 2)


def test_frame_shape() -> None:
    x = np.arange(100, dtype=np.float64)
    frames = frame_signal(x, frame_length=20, hop_length=10)
    assert frames.shape == (9, 20)


def test_overlap_add_reconstructs_without_overlap() -> None:
    rng = make_rng(0)
    x = rng.standard_normal(64)
    frames = frame_signal(x, frame_length=16, hop_length=16)
    rec = overlap_add(frames, hop_length=16, length=64)
    assert np.allclose(rec, x, atol=1e-9)


def test_overlap_add_reconstructs_with_overlap() -> None:
    rng = make_rng(1)
    x = rng.standard_normal(80)
    frames = frame_signal(x, frame_length=20, hop_length=5)
    rec = overlap_add(frames, hop_length=5, length=80)
    assert np.allclose(rec, x, atol=1e-9)


def test_hann_window_properties() -> None:
    w = hann_window(64)
    assert w.shape == (64,)
    assert np.all(w >= 0.0)
    assert np.all(w <= 1.0)
    assert abs(w[0]) < 1e-12


def test_apply_window_broadcasts() -> None:
    frames = np.ones((3, 8))
    w = hann_window(8)
    out = apply_window(frames, w)
    assert out.shape == (3, 8)
    assert np.allclose(out[0], w)
