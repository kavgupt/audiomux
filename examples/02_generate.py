"""Generate audio tokens with an (untrained) multitask model.

Run it with ``python examples/02_generate.py``.

The decoder weights are random here, so the audio is noise -- the point is to
show the autoregressive generation loop and task conditioning end to end.
"""

from __future__ import annotations

import numpy as np

from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.data.synthetic import sine_wave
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
        max_seq_len=128,
    )
    wave = model.generate("generate", num_tokens=32, rng=make_rng(1), temperature=0.9, top_k=8)
    rms = float(np.sqrt(np.mean(wave**2)))
    print(f"generated {len(wave)} samples, rms={rms:.4f}")


if __name__ == "__main__":
    main()
