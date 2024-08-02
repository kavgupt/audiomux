"""Discrete audio codecs: turn waveforms into token streams and back.

The pipeline is intentionally simple and fully classical:

    waveform -> mu-law companding -> framing -> vector quantization -> tokens

None of it is learned end to end; the only trainable piece is the VQ codebook,
which is fit with k-means. That keeps the token space inspectable and the whole
thing runnable without a GPU.
"""
