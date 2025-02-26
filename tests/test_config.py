import pytest

from audiomux.model.config import ModelConfig


def test_defaults_are_consistent() -> None:
    config = ModelConfig(vocab_size=10)
    assert config.d_head == config.d_model // config.n_head


def test_computed_head_dim() -> None:
    config = ModelConfig(vocab_size=10, d_model=32, n_head=4)
    assert config.d_head == 8


def test_vocab_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=0)


def test_d_model_must_divide_by_heads() -> None:
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, d_model=10, n_head=3)


def test_max_seq_len_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, max_seq_len=0)
