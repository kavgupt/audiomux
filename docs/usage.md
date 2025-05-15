# Usage

## Install

```bash
pip install audiomux          # runtime (numpy only)
uv sync --extra dev           # from source, with the dev tools
```

## Tokenizing audio

```python
from audiomux import AudioTokenizer
from audiomux.data.synthetic import sine_wave

wave = sine_wave(220.0, duration=0.5)
tokenizer = AudioTokenizer(frame_length=64, hop_length=32, num_codes=128, seed=0)
tokenizer.fit(wave, n_iter=20)

tokens = tokenizer.encode(wave)
reconstruction = tokenizer.decode(tokens, length=len(wave))
```

The tokenizer must be `fit` before `encode`; fitting trains the VQ codebook on
the frames of the (companded) signal.

## Building the multitask model

```python
from audiomux import MultiTaskModel

model = MultiTaskModel.build(
    tokenizer,
    n_layer=2, n_head=2, d_model=64, d_ff=128, max_seq_len=256,
)
```

`build` derives the vocabulary size from the tokenizer and the task registry, so
the reserved task tokens and the audio tokens always line up.

## Running tasks

```python
generated = model.generate("generate", num_tokens=48)
enhanced = model.enhance(noisy_waveform)
separated = model.separate(mixture_waveform)
```

`enhance` and `separate` condition the shared model on the input audio (as a
prompt) and then decode the continuation. All three go through the same weights.

## Training

```python
from audiomux.data.synthetic import make_task_dataset
from audiomux.tasks.registry import TaskRegistry
from audiomux.train.loop import train, evaluate

registry = TaskRegistry()
data = make_task_dataset("generate", tokenizer, registry, rng=make_rng(0))
history = train(model.model, data, epochs=15, lr=0.02, grad_clip=1.0)
print(history[0], "->", history[-1])
```

## Saving and loading

```python
model.save("bundle.npz")
restored = MultiTaskModel.load("bundle.npz")
```

The bundle stores the codebook, the decoder weights and the task list in a
single `.npz` (no pickle, so it loads safely).

## Command line

```bash
audiomux info
audiomux tokenize --freq 220 --codes 128
audiomux generate --task generate --tokens 32
audiomux train --epochs 10
```
