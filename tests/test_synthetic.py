import numpy as np

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import make_task_dataset, noisy_sine, sine_wave, white_noise
from audiomux.tasks.registry import TaskRegistry
from audiomux.utils import make_rng


def test_sine_wave_shape_and_range() -> None:
    wave = sine_wave(5.0, duration=0.5, sample_rate=8000)
    assert wave.shape == (4000,)
    assert wave.max() <= 0.6 + 1e-9
    assert wave.min() >= -0.6 - 1e-9


def test_noisy_sine_differs_from_clean() -> None:
    clean, noisy = noisy_sine(6.0, duration=0.1, sample_rate=8000, noise_level=0.2, rng=make_rng(0))
    assert clean.shape == noisy.shape
    assert np.mean((clean - noisy) ** 2) > 0.0


def test_white_noise_is_seeded() -> None:
    first = white_noise(0.1, 8000, rng=make_rng(3))
    second = white_noise(0.1, 8000, rng=make_rng(3))
    assert np.array_equal(first, second)


def test_task_dataset_structure() -> None:
    rng = make_rng(0)
    tokenizer = AudioTokenizer(
        frame_length=32, hop_length=16, num_codes=16, sample_rate=8000, seed=0
    )
    tokenizer.fit(sine_wave(8.0, duration=0.2, sample_rate=8000), n_iter=5)
    registry = TaskRegistry()
    data = make_task_dataset("generate", tokenizer, registry, rng, num_sequences=6, duration=0.05)
    assert len(data) == 6
    for seq in data:
        assert seq[0] == registry.token_id("generate")
        assert np.all(seq[1:] >= registry.audio_offset)
        assert np.all(seq[1:] < registry.vocab_size(tokenizer.num_codes))
