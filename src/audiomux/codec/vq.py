"""A k-means vector quantizer.

This is the only trainable part of the codec. Frames of the companded signal
are clustered; each cluster centroid becomes a codebook entry, and a frame is
encoded as the index of its nearest centroid.
"""

from __future__ import annotations

import numpy as np

from audiomux._typing import Array, ArrayLike, IntArray
from audiomux.utils import make_rng


class VectorQuantizer:
    """Nearest-neighbour quantizer with a k-means-trained codebook."""

    def __init__(self, num_codes: int, dim: int, seed: int | None = None) -> None:
        if num_codes <= 0:
            raise ValueError("num_codes must be positive")
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.num_codes = num_codes
        self.dim = dim
        self._rng = make_rng(seed)
        self.codebook: Array = self._rng.standard_normal((num_codes, dim)) * 0.1

    def _distances(self, data: Array) -> Array:
        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, computed for all pairs at once.
        x_sq = np.sum(data * data, axis=1, keepdims=True)
        c_sq = np.sum(self.codebook * self.codebook, axis=1)
        cross = data @ self.codebook.T
        dists: Array = x_sq - 2.0 * cross + c_sq
        return dists

    def encode(self, data: ArrayLike) -> IntArray:
        """Return the nearest codebook index for every frame."""
        matrix = np.asarray(data, dtype=np.float64)
        indices: IntArray = np.argmin(self._distances(matrix), axis=1).astype(np.int64)
        return indices

    def decode(self, indices: ArrayLike) -> Array:
        """Map codebook indices back to their centroid vectors."""
        out: Array = self.codebook[np.asarray(indices, dtype=np.int64)]
        return out

    def quantization_error(self, data: ArrayLike) -> float:
        """Mean squared reconstruction error over all frames."""
        matrix = np.asarray(data, dtype=np.float64)
        recon = self.decode(self.encode(matrix))
        return float(np.mean(np.sum((matrix - recon) ** 2, axis=1)))

    def fit(self, data: ArrayLike, n_iter: int = 10) -> list[float]:
        """Run Lloyd's algorithm and return the error after each iteration."""
        matrix = np.asarray(data, dtype=np.float64)
        n = matrix.shape[0]
        perm = self._rng.permutation(n)
        for c in range(self.num_codes):
            self.codebook[c] = matrix[perm[c % n]]
        history: list[float] = []
        for _ in range(n_iter):
            codes = self.encode(matrix)
            for c in range(self.num_codes):
                mask = codes == c
                if bool(np.any(mask)):
                    self.codebook[c] = matrix[mask].mean(axis=0)
            history.append(self.quantization_error(matrix))
        return history
