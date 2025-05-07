"""audiomux: one decoder-only model for many audio tasks."""

from audiomux._version import __version__
from audiomux.codec.tokenizer import AudioTokenizer
from audiomux.model.config import ModelConfig
from audiomux.model.transformer import TransformerDecoder
from audiomux.tasks.pipeline import MultiTaskModel
from audiomux.tasks.registry import TaskRegistry

__all__ = [
    "AudioTokenizer",
    "ModelConfig",
    "MultiTaskModel",
    "TaskRegistry",
    "TransformerDecoder",
    "__version__",
]
