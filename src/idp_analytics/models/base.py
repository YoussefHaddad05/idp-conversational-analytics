"""Abstract base interface and parameter helpers for all 6 sequence-labeling models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def count_parameters(model: Any, trainable_only: bool = True) -> int:
    """Return total (or trainable) parameter count for a PyTorch module or custom tagger."""
    if hasattr(model, "parameters") and callable(model.parameters):
        return sum(
            int(p.numel())
            for p in model.parameters()
            if not trainable_only or getattr(p, "requires_grad", True)
        )
    if hasattr(model, "param_count"):
        return int(model.param_count)
    return 0


class BaseSequenceTagger(ABC):
    """Unified interface shared across HMM, BiRNN, BiLSTM-CRF, BiGRU-CRF, BERT, and LayoutLMv3."""

    @abstractmethod
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Train or fit the sequence tagger on training data."""

    @abstractmethod
    def predict(self, tokens_list: Sequence[Sequence[str]], **kwargs: Any) -> list[list[str]]:
        """Predict word-level BIO tag strings for each input token sequence."""

    @abstractmethod
    def save(self, output_dir: str | Path) -> Path:
        """Persist model weights/parameters and metadata to disk."""

    @classmethod
    @abstractmethod
    def load(cls, checkpoint_path: str | Path, **kwargs: Any) -> BaseSequenceTagger:
        """Restore a saved sequence tagger from disk."""
