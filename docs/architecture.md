# Architecture

`audiomux` is deliberately small. Every stage is a plain NumPy function or a
`Module` with explicit `forward` / `backward` methods.

## Package layout

```
audiomux/
├── codec/          waveform <-> discrete tokens
│   ├── mulaw.py        mu-law companding + integer quantization
│   ├── framing.py      framing and overlap-add reconstruction
│   ├── vq.py           k-means vector quantizer (the only trained codec part)
│   └── tokenizer.py    AudioTokenizer: the full encode/decode pipeline
├── model/          the shared decoder
│   ├── config.py       ModelConfig (validated hyper-parameters)
│   ├── functional.py   softmax, gelu, cross-entropy and their gradients
│   ├── layers.py       Module base, Linear, LayerNorm, Embedding
│   ├── attention.py    causal multi-head self-attention
│   ├── transformer.py  MLP, Block, TransformerDecoder
│   └── sampling.py     greedy / temperature / top-k / top-p
├── optim/          SGD and Adam
├── tasks/          registry.py (token layout) and pipeline.py (MultiTaskModel)
├── train/          loop.py (batching, training, evaluation, grad clipping)
├── data/           synthetic.py (tones, noise, task datasets)
├── audioio/        wav.py (mono WAV read/write, standard library only)
└── utils/          seeding, logging, running-average meter
```

## The Module system

Layers subclass `Module`. Each keeps two dicts, `params` and `grads`, keyed by
name. Gradients are accumulated **in place** so a whole model shares one
`zero_grad()` and a single optimizer step:

- `forward(x)` caches whatever the backward pass needs.
- `backward(dout)` returns `dx` and adds to `grads` with `+=`.
- `named_parameters()` walks the module tree and yields
  `(name, param, grad)` triples that the optimizers consume directly.

Because gradients are never reassigned (only `+=`, `fill(0.0)` or scatter-add),
the array objects are stable and the optimizer can hold references to them.

## Why one sequence at a time

Attention and layer-norm backward are written for a single 2-D
`(seq_len, d_model)` sequence. Batching is handled by the training loop, which
runs each example through and accumulates gradients before stepping. This keeps
every backward derivation a plain 2-D affair that finite-difference checks can
verify cheaply — see `tests/test_layers.py`, `tests/test_attention.py` and
`tests/test_transformer.py`.

## Data flow for a task

```
audio ─▶ AudioTokenizer.encode ─▶ codes
codes ─▶ TaskRegistry.to_model_tokens ─▶ audio tokens
[task token] + audio tokens ─▶ TransformerDecoder ─▶ logits ─▶ sample
sampled tokens ─▶ TaskRegistry.to_audio_codes ─▶ AudioTokenizer.decode ─▶ audio
```
