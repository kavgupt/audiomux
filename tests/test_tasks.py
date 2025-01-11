import numpy as np
import pytest

from audiomux.tasks.registry import DEFAULT_TASKS, TaskRegistry


def test_default_tasks_have_sequential_ids() -> None:
    reg = TaskRegistry()
    assert reg.num_tasks == 3
    assert sorted(reg.token_id(name) for name in reg.names()) == [0, 1, 2]


def test_name_roundtrip() -> None:
    reg = TaskRegistry()
    for name in DEFAULT_TASKS:
        assert reg.name_of(reg.token_id(name)) == name


def test_unknown_task_raises() -> None:
    reg = TaskRegistry()
    with pytest.raises(KeyError):
        reg.token_id("nonsense")


def test_duplicate_task_names_rejected() -> None:
    with pytest.raises(ValueError):
        TaskRegistry(["a", "a"])


def test_token_offset_roundtrip() -> None:
    reg = TaskRegistry()
    codes = np.array([0, 1, 5, 9], dtype=np.int64)
    tokens = reg.to_model_tokens(codes)
    assert np.all(tokens >= reg.audio_offset)
    assert np.array_equal(reg.to_audio_codes(tokens), codes)


def test_vocab_size_adds_task_tokens() -> None:
    reg = TaskRegistry()
    assert reg.vocab_size(256) == 256 + 3
