# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-07-13

### Added
- Classical audio codec: mu-law companding, framing / overlap-add and a k-means
  vector quantizer, wrapped in `AudioTokenizer`.
- Decoder-only transformer written from scratch in NumPy, with hand-derived,
  finite-difference-checked backward passes.
- Task registry and `MultiTaskModel` pipeline for `generate`, `enhance` and
  `separate` through a single set of weights.
- Training loop with Adam, gradient clipping and evaluation.
- CLI (`audiomux info | tokenize | generate | train`), four runnable examples
  and save/load of a model bundle.

[0.1.0]: https://github.com/kavgupt/audiomux/releases/tag/v0.1.0
