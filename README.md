# audiomux

One decoder-only model for many audio tasks.

The idea: instead of shipping a seperate model for denoising, one for
separation, and one for generation, train a single autoregressive decoder over
discrete audio tokens and pick the behaviour with a task token.

Pure NumPy, no heavy runtime deps. Work in progress.
