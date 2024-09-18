"""Mu-law companding.

Mu-law is the classic telephony non-linearity: it allocates more quantization
levels to the quiet parts of a signal where the ear is more sensitive. We use
it as the first stage of the codec so that a modest number of VQ codes covers
the dynamic range gracefully.
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array

DEFAULT_MU = 255


def mu_law_encode(x: Array, mu: int = DEFAULT_MU) -> Array:
    """Compress a waveform in ``[-1, 1]`` through the mu-law curve.

    The output stays in ``[-1, 1]`` but with the amplitude axis warped so that
    small magnitudes are stretched out.
    """
    m = float(mu)
    signal = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    out: Array = np.sign(signal) * np.log1p(m * np.abs(signal)) / np.log1p(m)
    return out


def mu_law_decode(y: Array, mu: int = DEFAULT_MU) -> Array:
    """Invert :func:`mu_law_encode`, mapping ``[-1, 1]`` back to a waveform."""
    m = float(mu)
    companded = np.asarray(y, dtype=np.float64)
    magnitude = (np.power(1.0 + m, np.abs(companded)) - 1.0) / m
    out: Array = np.sign(companded) * magnitude
    return out
