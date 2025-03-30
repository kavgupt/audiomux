import numpy as np

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import make_task_dataset, sine_wave
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.tasks.registry import TaskRegistry
from audiomux.train.loop import clip_grad_norm, evaluate, iter_minibatches, train
from audiomux.utils import make_rng


def _setup() -> tuple[MultiTaskModel, list[np.ndarray]]:
    tokenizer = AudioTokenizer(
        frame_length=32, hop_length=16, num_codes=16, sample_rate=8000, seed=0
    )
    tokenizer.fit(sine_wave(8.0, 0.2, 8000), n_iter=5)
    registry = TaskRegistry()
    model = MultiTaskModel.build(
        tokenizer, registry, make_rng(0), n_layer=1, n_head=2, d_model=16, d_ff=32, max_seq_len=64
    )
    data = make_task_dataset(
        "generate", tokenizer, registry, make_rng(1), num_sequences=16, duration=0.05
    )
    return model, data


def test_training_reduces_loss() -> None:
    model, data = _setup()
    history = train(model.model, data, epochs=10, lr=0.02, batch_size=4, rng=make_rng(2))
    assert history[-1] < history[0]


def test_evaluate_improves_after_training() -> None:
    model, data = _setup()
    before = evaluate(model.model, data)
    train(model.model, data, epochs=10, lr=0.02, batch_size=4, rng=make_rng(3))
    after = evaluate(model.model, data)
    assert after < before


def test_iter_minibatches_covers_all_sequences() -> None:
    sequences = [np.array([i, i + 1], dtype=np.int64) for i in range(10)]
    batches = list(iter_minibatches(sequences, 3, make_rng(0)))
    assert sum(len(batch) for batch in batches) == 10


def test_clip_grad_norm_caps_the_norm() -> None:
    model, _ = _setup()
    model.model.zero_grad()
    for _, _, grad in model.model.named_parameters():
        grad += 100.0
    pre_norm = clip_grad_norm(model.model, 1.0)
    assert pre_norm > 1.0
    post_sq = sum(float(np.sum(grad * grad)) for _, _, grad in model.model.named_parameters())
    assert np.sqrt(post_sq) <= 1.0 + 1e-3
