"""Turn a waveform into a stream of discrete tokens and back.

Encoding:  waveform -> mu-law -> frames -> VQ indices (tokens)
Decoding:  tokens -> VQ centroids -> overlap-add -> inverse mu-law
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array, ArrayLike, IntArray
from audiomux.codec.framing import frame_signal, overlap_add
from audiomux.codec.mulaw import mu_law_decode, mu_law_encode
from audiomux.codec.vq import VectorQuantizer


class AudioTokenizer:
    """Frame-level audio tokenizer backed by a VQ codebook."""

    def __init__(
        self,
        frame_length: int = 64,
        hop_length: int = 32,
        num_codes: int = 256,
        mu: int = 255,
        sample_rate: int = 16000,
        seed: int | None = None,
    ) -> None:
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.num_codes = num_codes
        self.mu = mu
        self.sample_rate = sample_rate
        self._vq = VectorQuantizer(num_codes, frame_length, seed=seed)
        self._fitted = False

    @property
    def vocab_size(self) -> int:
        return self.num_codes

    def _frames(self, waveform: ArrayLike) -> Array:
        companded = mu_law_encode(waveform, self.mu)
        return frame_signal(companded, self.frame_length, self.hop_length)

    def fit(self, waveform: ArrayLike, n_iter: int = 10) -> AudioTokenizer:
        """Fit the VQ codebook on the frames of ``waveform``."""
        self._vq.fit(self._frames(waveform), n_iter=n_iter)
        self._fitted = True
        return self

    def encode(self, waveform: ArrayLike) -> IntArray:
        """Encode a waveform into a 1-D array of token ids."""
        if not self._fitted:
            raise RuntimeError("tokenizer must be fit() before encode()")
        return self._vq.encode(self._frames(waveform))

    def decode(self, tokens: ArrayLike, length: int | None = None) -> Array:
        """Reconstruct a waveform from token ids."""
        frames = self._vq.decode(np.asarray(tokens, dtype=np.int64))
        companded = overlap_add(frames, self.hop_length, length=length)
        return mu_law_decode(companded, self.mu)

    @property
    def codebook(self) -> Array:
        """The current VQ codebook (num_codes x frame_length)."""
        return self._vq.codebook

    def load_codebook(self, codebook: ArrayLike) -> None:
        """Install a pre-trained codebook, marking the tokenizer as fitted."""
        self._vq.codebook = np.asarray(codebook, dtype=np.float64)
        self._fitted = True
