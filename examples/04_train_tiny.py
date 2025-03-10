"""Train the shared decoder on a tiny synthetic task, then sample from it.

Run it with ``python examples/04_train_tiny.py``.
"""

from __future__ import annotations

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import make_task_dataset, sine_wave
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.tasks.registry import TaskRegistry
from audiomux.train.loop import train
from audiomux.utils import make_rng


def main() -> None:
    tokenizer = AudioTokenizer(
        frame_length=32, hop_length=16, num_codes=16, sample_rate=8000, seed=0
    )
    tokenizer.fit(sine_wave(8.0, duration=0.2, sample_rate=8000), n_iter=8)
    registry = TaskRegistry()
    model = MultiTaskModel.build(
        tokenizer, registry, make_rng(0), n_layer=1, n_head=2, d_model=16, d_ff=32, max_seq_len=64
    )

    data = make_task_dataset(
        "generate", tokenizer, registry, make_rng(1), num_sequences=24, duration=0.05
    )
    history = train(model.model, data, epochs=15, lr=0.02, batch_size=4, rng=make_rng(2))
    print(f"loss {history[0]:.4f} -> {history[-1]:.4f}")

    wave = model.generate("generate", num_tokens=16, rng=make_rng(3))
    print(f"sampled {len(wave)} samples after training")


if __name__ == "__main__":
    main()
