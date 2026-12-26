"""Lazy-cached local NER inference loader across the 5 locked WildReceipt checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from idp_analytics.config import resolve_path

MODEL_CHECKPOINT_PATHS: dict[str, Path] = {
    "bilstm_crf": Path("artifacts/checkpoints/bilstm_crf_best_model.pt"),
    "bigru_crf": Path("artifacts/checkpoints/bigru_crf_best_model.pt"),
    "birnn_crf": Path("artifacts/checkpoints/birnn_crf_best_model.pt"),
    "hmm": Path("artifacts/checkpoints/hmm_best_model.pt"),
    "layoutlmv3": Path("artifacts/checkpoints/layoutlmv3"),
}


def list_available_models() -> list[str]:
    """Return names of locked NER models whose checkpoints are present on disk."""
    available: list[str] = []
    for name, rel_path in MODEL_CHECKPOINT_PATHS.items():
        if resolve_path(rel_path).exists():
            available.append(name)
    return available


class LocalNERRunner:
    """Thread-safe lazy cache for local CPU/GPU NER sequence tagger inference."""

    def __init__(self, *, default_model: str = "bilstm_crf", device: str = "cpu") -> None:
        self.default_model = default_model
        self.device = device
        self._cache: dict[str, Any] = {}

    def _load_model(self, model_name: str) -> Any:
        key = model_name.strip().lower()
        if key in self._cache:
            return self._cache[key]
        if key not in MODEL_CHECKPOINT_PATHS:
            supported = ", ".join(sorted(MODEL_CHECKPOINT_PATHS))
            raise ValueError(f"Unsupported NER model '{model_name}'. Expected one of: {supported}")
        ckpt_path = resolve_path(MODEL_CHECKPOINT_PATHS[key])
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint for NER model '{key}' not found at '{ckpt_path}'."
            )

        if key == "bilstm_crf":
            from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF

            model = BiLSTMCRF.load(ckpt_path, device=self.device)
        elif key == "bigru_crf":
            from idp_analytics.models.neural.bigru_crf import BiGRUCRF

            model = BiGRUCRF.load(ckpt_path, device=self.device)
        elif key == "birnn_crf":
            from idp_analytics.models.neural.rnn import BiRNNCRF

            model = BiRNNCRF.load(ckpt_path, device=self.device)
        elif key == "hmm":
            from idp_analytics.models.hmm.model import HMMTagger

            model = HMMTagger.load(ckpt_path)
        else:
            from idp_analytics.models.transformers.layoutlmv3 import LayoutLMv3Tagger

            model = LayoutLMv3Tagger.load(ckpt_path, device=self.device)

        self._cache[key] = model
        return model

    def predict_tags(
        self,
        model_name: str | None,
        tokens: Sequence[str],
        bboxes: Sequence[Sequence[int]] | None = None,
        *,
        image_path: str | Path | None = None,
        image: Image.Image | None = None,
    ) -> list[str]:
        """Run NER inference on one document and return aligned word-level BIO tags."""
        if not tokens:
            return []
        key = (model_name or self.default_model).strip().lower()
        tagger = self._load_model(key)

        if key == "layoutlmv3":
            preds = tagger.predict(
                [list(tokens)],
                bboxes=[list(bboxes)] if bboxes is not None else None,
                images=[image] if image is not None else None,
                image_paths=[image_path] if (image is None and image_path is not None) else None,
                device=self.device,
                batch_size=1,
            )
            return list(preds[0])

        if key == "hmm":
            preds = tagger.predict([list(tokens)])
            return list(preds[0])

        preds = tagger.predict([list(tokens)], device=self.device, batch_size=1)
        return list(preds[0])
