import numpy as np

from audiomux.model.sampling import greedy, sample, top_k_filter, top_p_filter
from audiomux.utils import make_rng


def test_greedy_picks_argmax() -> None:
    logits = np.array([0.1, 2.0, -1.0, 0.5])
    assert greedy(logits) == 1


def test_zero_temperature_is_greedy() -> None:
    logits = np.array([0.1, 2.0, -1.0, 0.5])
    assert sample(logits, make_rng(0), temperature=0.0) == 1


def test_sampling_is_deterministic_with_seed() -> None:
    logits = np.array([1.0, 2.0, 3.0, 0.5])
    first = sample(logits, make_rng(42), temperature=1.0)
    second = sample(logits, make_rng(42), temperature=1.0)
    assert first == second


def test_top_k_restricts_support() -> None:
    logits = np.array([5.0, 4.0, -10.0, -10.0, -10.0])
    rng = make_rng(1)
    seen = {sample(logits, rng, temperature=1.0, top_k=2) for _ in range(200)}
    assert seen <= {0, 1}


def test_top_k_filter_keeps_k_largest() -> None:
    logits = np.array([1.0, 3.0, 2.0, 0.0])
    filtered = top_k_filter(logits, 2)
    assert np.isneginf(filtered[0])
    assert np.isneginf(filtered[3])
    assert filtered[1] == 3.0
    assert filtered[2] == 2.0


def test_top_p_filter_drops_the_tail() -> None:
    logits = np.array([10.0, 9.0, -5.0, -6.0])
    filtered = top_p_filter(logits, 0.9)
    assert np.isneginf(filtered[2])
    assert np.isneginf(filtered[3])


def test_top_p_sampling_restricts_support() -> None:
    logits = np.array([10.0, 9.0, -20.0, -20.0])
    rng = make_rng(0)
    seen = {sample(logits, rng, temperature=1.0, top_p=0.95) for _ in range(200)}
    assert seen <= {0, 1}
