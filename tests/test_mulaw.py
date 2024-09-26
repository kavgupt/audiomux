import numpy as np

from audiomux.codec.mulaw import dequantize, mu_law_decode, mu_law_encode, quantize
from audiomux.utils import make_rng


def test_encode_stays_in_range() -> None:
    x = np.linspace(-1.0, 1.0, 101)
    y = mu_law_encode(x)
    assert np.all(y <= 1.0 + 1e-9)
    assert np.all(y >= -1.0 - 1e-9)


def test_encode_is_monotonic() -> None:
    x = np.linspace(-1.0, 1.0, 50)
    y = mu_law_encode(x)
    assert np.all(np.diff(y) > 0)


def test_companding_roundtrip_is_exact() -> None:
    rng = make_rng(0)
    x = rng.uniform(-1.0, 1.0, size=256)
    recovered = mu_law_decode(mu_law_encode(x))
    assert np.max(np.abs(recovered - x)) < 1e-9


def test_quantize_produces_valid_codes() -> None:
    rng = make_rng(1)
    x = rng.uniform(-1.0, 1.0, size=1024)
    codes = quantize(x)
    assert codes.dtype == np.int64
    assert codes.min() >= 0
    assert codes.max() <= 255


def test_quantize_roundtrip_is_close() -> None:
    rng = make_rng(2)
    x = rng.uniform(-0.9, 0.9, size=2048)
    recovered = dequantize(quantize(x))
    assert np.mean(np.abs(recovered - x)) < 0.02
