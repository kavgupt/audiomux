from itertools import pairwise

import numpy as np

from audiomux.codec.vq import VectorQuantizer
from audiomux.utils import make_rng


def test_encode_decode_shapes() -> None:
    rng = make_rng(0)
    data = rng.standard_normal((50, 4))
    vq = VectorQuantizer(num_codes=8, dim=4, seed=0)
    codes = vq.encode(data)
    assert codes.shape == (50,)
    assert codes.dtype == np.int64
    assert vq.decode(codes).shape == (50, 4)


def test_fit_recovers_clusters() -> None:
    rng = make_rng(1)
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0]])
    data = np.repeat(centers, 40, axis=0) + rng.standard_normal((120, 2)) * 0.2
    vq = VectorQuantizer(num_codes=3, dim=2, seed=2)
    history = vq.fit(data, n_iter=15)
    assert history[-1] < history[0]
    assert history[-1] < 0.5


def test_fit_error_is_non_increasing() -> None:
    rng = make_rng(3)
    data = rng.standard_normal((60, 3))
    vq = VectorQuantizer(num_codes=6, dim=3, seed=4)
    history = vq.fit(data, n_iter=10)
    for earlier, later in pairwise(history):
        assert later <= earlier + 1e-9
