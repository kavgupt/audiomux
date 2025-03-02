import numpy as np

from audiomux.utils import make_rng
from audiomux.utils.metrics import AverageMeter


def test_make_rng_is_reproducible() -> None:
    first = make_rng(0).standard_normal(5)
    second = make_rng(0).standard_normal(5)
    assert np.array_equal(first, second)


def test_make_rng_differs_by_seed() -> None:
    first = make_rng(0).standard_normal(5)
    second = make_rng(1).standard_normal(5)
    assert not np.array_equal(first, second)


def test_average_meter_tracks_mean() -> None:
    meter = AverageMeter()
    meter.update(1.0)
    meter.update(3.0)
    assert meter.average == 2.0
    meter.update(2.0, n=2)
    assert meter.count == 4


def test_average_meter_reset() -> None:
    meter = AverageMeter()
    meter.update(5.0)
    meter.reset()
    assert meter.average == 0.0
    assert meter.count == 0
