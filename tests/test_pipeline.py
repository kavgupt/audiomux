from pathlib import Path

import numpy as np
import pytest

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import noisy_sine, sine_wave
from audiomux.model.config import ModelConfig
from audiomux.model.transformer import TransformerDecoder
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.tasks.registry import TaskRegistry
from audiomux.utils import make_rng


def _pipeline() -> MultiTaskModel:
    tokenizer = AudioTokenizer(
        frame_length=32, hop_length=16, num_codes=16, sample_rate=8000, seed=0
    )
    tokenizer.fit(sine_wave(8.0, duration=0.2, sample_rate=8000), n_iter=5)
    return MultiTaskModel.build(
        tokenizer,
        TaskRegistry(),
        make_rng(0),
        n_layer=1,
        n_head=2,
        d_model=16,
        d_ff=32,
        max_seq_len=64,
    )


def test_build_vocab_matches() -> None:
    model = _pipeline()
    assert model.model.config.vocab_size == model.registry.vocab_size(model.tokenizer.num_codes)


def test_build_rejects_mismatched_vocab() -> None:
    tokenizer = AudioTokenizer(num_codes=16, seed=0)
    tokenizer.fit(sine_wave(8.0, 0.2, 16000), n_iter=3)
    bad_model = TransformerDecoder(ModelConfig(vocab_size=5), make_rng(0))
    with pytest.raises(ValueError):
        MultiTaskModel(tokenizer, bad_model, TaskRegistry())


def test_generate_returns_waveform() -> None:
    model = _pipeline()
    wave = model.generate("generate", num_tokens=8, rng=make_rng(1))
    assert wave.ndim == 1
    assert wave.shape[0] > 0


def test_enhance_and_separate_shapes() -> None:
    model = _pipeline()
    _, noisy = noisy_sine(8.0, duration=0.05, sample_rate=8000, rng=make_rng(2))
    enhanced = model.enhance(noisy, rng=make_rng(3))
    separated = model.separate(noisy, rng=make_rng(4))
    assert enhanced.ndim == 1 and enhanced.shape[0] > 0
    assert separated.ndim == 1 and separated.shape[0] > 0


def test_generation_is_deterministic_with_seed() -> None:
    model = _pipeline()
    first = model.generate("generate", 6, rng=make_rng(7))
    second = model.generate("generate", 6, rng=make_rng(7))
    assert np.array_equal(first, second)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    model = _pipeline()
    original = model.generate("generate", 6, rng=make_rng(9))
    path = tmp_path / "model.npz"
    model.save(path)

    restored = MultiTaskModel.load(path)
    replayed = restored.generate("generate", 6, rng=make_rng(9))
    assert np.allclose(original, replayed)
