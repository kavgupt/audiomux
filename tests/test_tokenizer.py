import numpy as np
import pytest
from numpy.typing import NDArray

from audiomux.codec.tokenizer import AudioTokenizer


def _tone(n: int = 2048) -> NDArray[np.float64]:
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    tone: NDArray[np.float64] = 0.6 * np.sin(2.0 * np.pi * 6.0 * t) + 0.2 * np.sin(
        2.0 * np.pi * 11.0 * t
    )
    return tone


def test_encode_requires_fit() -> None:
    tok = AudioTokenizer(frame_length=32, hop_length=16, num_codes=16, seed=0)
    with pytest.raises(RuntimeError):
        tok.encode(_tone())


def test_roundtrip_shapes_and_quality() -> None:
    x = _tone(2048)
    tok = AudioTokenizer(frame_length=32, hop_length=16, num_codes=64, seed=0)
    tok.fit(x, n_iter=20)
    tokens = tok.encode(x)
    assert tokens.ndim == 1
    assert int(tokens.max()) < tok.vocab_size
    rec = tok.decode(tokens, length=len(x))
    assert rec.shape == x.shape
    corr = float(np.corrcoef(rec, x)[0, 1])
    assert corr > 0.7


def test_vocab_size_matches_codebook() -> None:
    tok = AudioTokenizer(num_codes=128)
    assert tok.vocab_size == 128
