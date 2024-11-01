"""Fit a tokenizer on a tone and report reconstruction error.

Run it with ``python examples/01_tokenize.py``.
"""

from __future__ import annotations

import numpy as np

from audiomux.codec.tokenizer import AudioTokenizer


def main() -> None:
    t = np.linspace(0.0, 1.0, 4000, endpoint=False)
    wave = 0.6 * np.sin(2.0 * np.pi * 8.0 * t) + 0.2 * np.sin(2.0 * np.pi * 17.0 * t)

    tokenizer = AudioTokenizer(frame_length=64, hop_length=32, num_codes=128, seed=0)
    tokenizer.fit(wave, n_iter=25)

    tokens = tokenizer.encode(wave)
    reconstruction = tokenizer.decode(tokens, length=len(wave))
    mse = float(np.mean((reconstruction - wave) ** 2))

    print(f"waveform samples : {len(wave)}")
    print(f"tokens           : {len(tokens)} (vocab {tokenizer.vocab_size})")
    print(f"reconstruction MSE: {mse:.6f}")


if __name__ == "__main__":
    main()
