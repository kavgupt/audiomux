# API reference

The most-used names are re-exported from the top-level package:

```python
from audiomux import (
    AudioTokenizer,
    ModelConfig,
    MultiTaskModel,
    TaskRegistry,
    TransformerDecoder,
    __version__,
)
```

## Codec

**`AudioTokenizer(frame_length=64, hop_length=32, num_codes=256, mu=255, sample_rate=16000, seed=None)`**

- `fit(waveform, n_iter=10) -> AudioTokenizer` — train the VQ codebook.
- `encode(waveform) -> IntArray` — waveform to token ids.
- `decode(tokens, length=None) -> Array` — token ids back to a waveform.
- `vocab_size -> int`, `codebook -> Array`, `load_codebook(codebook)`.

Lower-level helpers live in `audiomux.codec.mulaw`, `audiomux.codec.framing` and
`audiomux.codec.vq`.

## Tasks

**`TaskRegistry(task_names=("generate", "enhance", "separate"))`**

- `token_id(name) -> int`, `name_of(token_id) -> str`.
- `audio_offset -> int`, `vocab_size(num_audio_codes) -> int`.
- `to_model_tokens(codes) -> IntArray`, `to_audio_codes(tokens) -> IntArray`.

**`MultiTaskModel(tokenizer, model, registry)`** — also `MultiTaskModel.build(tokenizer, registry=None, rng=None, **model_kwargs)`.

- `generate(task, num_tokens, prompt=None, rng=None, temperature=1.0, top_k=None) -> Array`
- `enhance(noisy, ...) -> Array`, `separate(mixture, ...) -> Array`
- `save(path)`, `MultiTaskModel.load(path) -> MultiTaskModel`

## Model

**`ModelConfig(vocab_size, n_layer=2, n_head=2, d_model=32, d_ff=64, max_seq_len=128)`** —
validated on construction; exposes `d_head`.

**`TransformerDecoder(config, rng)`**

- `forward(idx) -> Array` (logits), `backward(d_logits) -> None`.
- `num_parameters() -> int`, `state_dict()`, `load_state_dict(state)`.

Sampling helpers: `audiomux.model.sampling.{greedy, sample, top_k_filter, top_p_filter}`.

## Training

`audiomux.train.loop`:

- `train(model, sequences, epochs=5, lr=1e-2, batch_size=8, rng=None, grad_clip=1.0) -> list[float]`
- `evaluate(model, sequences) -> float`
- `clip_grad_norm(model, max_norm) -> float`
- `iter_minibatches(sequences, batch_size, rng, shuffle=True)`

Optimizers: `audiomux.optim.{SGD, Adam}`.
