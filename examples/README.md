# Examples

Small, self-contained scripts. Each one runs on synthetic audio, so there is
nothing to download.

| Script | What it shows |
| --- | --- |
| `01_tokenize.py` | Fit the codec on a tone and measure reconstruction error |
| `02_generate.py` | Autoregressive generation with task conditioning |
| `03_multitask.py` | Generate, enhance and separate through one shared model |
| `04_train_tiny.py` | Train the decoder on a synthetic task and sample from it |

Run any of them from the repo root, e.g.:

```bash
python examples/01_tokenize.py
```
