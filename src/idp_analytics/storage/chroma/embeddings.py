"""Local embedding providers for ChromaDB indexing and RAG retrieval."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

DEFAULT_ONNX_MODEL_NAME = "all-MiniLM-L6-v2"


@runtime_checkable
class Embedder(Protocol):
    """Minimal embedding contract used by ChromaVectorStore."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _to_float_vectors(raw: Any, expected_count: int) -> list[list[float]]:
    vectors = raw.tolist() if hasattr(raw, "tolist") else raw
    result = [[float(value) for value in vec] for vec in vectors]
    if len(result) != expected_count:
        raise ValueError(
            f"Embedder returned {len(result)} vectors for {expected_count} input texts"
        )
    if any(not vec for vec in result):
        raise ValueError("Embedder returned an empty embedding vector")
    return result


class OnnxMiniLMEmbedder:
    """Lazy wrapper around ChromaDB's local ONNX all-MiniLM-L6-v2 model (CPU by default)."""

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        preferred_providers: Sequence[str] | None = ("CPUExecutionProvider",),
        model_name: str = DEFAULT_ONNX_MODEL_NAME,
    ) -> None:
        self.model_name = model_name
        env_dir = os.getenv("CHROMA_ONNX_MODEL_DIR")
        resolved_dir = model_dir if model_dir is not None else env_dir
        self.model_dir = Path(resolved_dir) if resolved_dir else None
        self.preferred_providers = list(preferred_providers) if preferred_providers else None
        self._fn: Any | None = None

    def _get_fn(self) -> Any:
        if self._fn is not None:
            return self._fn

        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

        if self.model_dir is not None:
            if not self.model_dir.is_dir():
                raise FileNotFoundError(
                    f"Configured CHROMA_ONNX_MODEL_DIR does not exist: {self.model_dir}"
                )
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = self.model_dir

        kwargs: dict[str, Any] = {}
        if self.preferred_providers is not None:
            kwargs["preferred_providers"] = self.preferred_providers
        self._fn = ONNXMiniLM_L6_V2(**kwargs)
        return self._fn

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        raw = self._get_fn()(list(texts))
        return _to_float_vectors(raw, expected_count=len(texts))

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query text must not be empty")
        return self.embed_documents([text])[0]


def create_default_embedder(model_dir: str | Path | None = None) -> OnnxMiniLMEmbedder:
    """Create the default local ONNX MiniLM embedder."""
    return OnnxMiniLMEmbedder(model_dir=model_dir)
