"""Run all three tasks through one shared model.

Run it with ``python examples/03_multitask.py``.

Every call below uses the same decoder weights; only the leading task token
(and any conditioning audio) changes.
"""

from __future__ import annotations

import numpy as np

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import noisy_sine, sine_wave
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.utils import make_rng


def main() -> None:
    tokenizer = AudioTokenizer(frame_length=64, hop_length=32, num_codes=64, seed=0)
    tokenizer.fit(sine_wave(220.0, duration=0.5), n_iter=15)
    model = MultiTaskModel.build(
        tokenizer,
        rng=make_rng(0),
        n_layer=2,
        n_head=2,
        d_model=32,
        d_ff=64,
        max_seq_len=256,
    )

    _, noisy = noisy_sine(220.0, duration=0.2, noise_level=0.2, rng=make_rng(1))
    outputs = {
        "generate": model.generate("generate", num_tokens=24, rng=make_rng(2)),
        "enhance": model.enhance(noisy, rng=make_rng(3)),
        "separate": model.separate(noisy, rng=make_rng(4)),
    }
    for name, wave in outputs.items():
        rms = float(np.sqrt(np.mean(wave**2)))
        print(f"{name:9s} -> {len(wave):4d} samples, rms={rms:.4f}")


if __name__ == "__main__":
    main()
