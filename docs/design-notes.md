# Design notes

## Why decoder-only and autoregressive

Audio, once tokenized, is just a sequence. A causal decoder that predicts the
next token is the simplest thing that can model it, and it gives every task the
same shape: *continue this sequence*. Enhancement continues a noisy prompt with
a clean version; separation continues a mixture with one source; generation
continues nothing at all. One training objective (next-token cross-entropy)
covers all of them.

## Why task conditioning instead of one model per task

Maintaining a denoiser, a separator and a generator means three codebases,
three training pipelines and three sets of weights that drift apart. Reserving a
handful of token ids as task markers lets a single set of weights specialise per
task while sharing everything they have in common (the codec, the acoustic
prior, the sampling loop). It is the cheapest possible form of multitask
learning and it keeps the surface area tiny.

## Why pure NumPy

The goal is a reference you can read end to end. NumPy keeps every operation
explicit — there is no autograd tape to trust, so the backward passes are
written out and checked against finite differences. That makes the repository a
teaching artifact as much as a library, and it runs anywhere Python does.

## Gradient checking as the test strategy

Rather than assert on opaque numbers, the tests verify *correctness of the
maths*. Each layer is checked in isolation (`tests/test_layers.py`,
`tests/test_attention.py`) and the whole decoder is checked end to end
(`tests/test_transformer.py`) by comparing analytic gradients to central finite
differences. If a backward pass is wrong, a test goes red.

## Known limitations

- The codec is classical (mu-law + VQ); it is not learned end to end, so token
  quality caps reconstruction quality.
- Training runs on toy synthetic signals. The point is to demonstrate that the
  shared, task-conditioned objective learns — not to reach state of the art.
- Everything is `float64` and single-sequence; this is for clarity and gradient
  checking, not throughput.

## Token layout

The model vocabulary is partitioned so that task markers and audio tokens never
collide:

```
id 0                      -> task "generate"
id 1                      -> task "enhance"
id 2                      -> task "separate"
id 3 .. 3 + num_codes - 1 -> audio codes (VQ indices shifted by audio_offset)
```

`audio_offset` equals the number of tasks, and `TaskRegistry.to_model_tokens` /
`to_audio_codes` move codec indices in and out of this range. During generation
the first `audio_offset` logits are forced to `-inf`, so the model can never
emit a task marker as if it were audio.
