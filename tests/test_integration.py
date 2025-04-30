"""End-to-end: fit the codec, train, generate, then save and reload."""

from pathlib import Path

import numpy as np

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import make_task_dataset, sine_wave
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.tasks.registry import TaskRegistry
from audiomux.train.loop import evaluate, train
from audiomux.utils import make_rng


def test_train_generate_save_load(tmp_path: Path) -> None:
    tokenizer = AudioTokenizer(
        frame_length=32, hop_length=16, num_codes=16, sample_rate=8000, seed=0
    )
    tokenizer.fit(sine_wave(8.0, 0.2, 8000), n_iter=6)
    registry = TaskRegistry()
    model = MultiTaskModel.build(
        tokenizer, registry, make_rng(0), n_layer=1, n_head=2, d_model=16, d_ff=32, max_seq_len=64
    )
    data = make_task_dataset(
        "generate", tokenizer, registry, make_rng(1), num_sequences=16, duration=0.05
    )

    before = evaluate(model.model, data)
    train(model.model, data, epochs=8, lr=0.02, batch_size=4, rng=make_rng(2))
    assert evaluate(model.model, data) < before

    wave = model.generate("generate", num_tokens=10, rng=make_rng(3))
    assert wave.shape[0] > 0

    path = tmp_path / "bundle.npz"
    model.save(path)
    reloaded = MultiTaskModel.load(path)

    original = model.generate("generate", num_tokens=10, rng=make_rng(4))
    replay = reloaded.generate("generate", num_tokens=10, rng=make_rng(4))
    assert np.allclose(original, replay)
