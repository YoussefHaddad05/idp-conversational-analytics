"""Dataset download and caching utilities for mathieu1256/FATURA2-invoices."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset

from idp_analytics.config import DatasetConfig, get_settings, load_dataset_config, resolve_path

logger = logging.getLogger(__name__)


def load_fatura2_dataset(
    dataset_config: DatasetConfig | None = None,
    cache_dir: str | Path | None = None,
    token: str | None = None,
) -> DatasetDict:
    """Download (or load from local cache) the FATURA2-invoices DatasetDict.

    Args:
        dataset_config: Optional validated DatasetConfig. Defaults to configs/dataset.yaml.
        cache_dir: Optional directory for Hugging Face dataset cache.
        token: Optional Hugging Face access token.

    Returns:
        Hugging Face DatasetDict containing `train` and `test` splits.
    """
    cfg = dataset_config or load_dataset_config()
    settings = get_settings()

    resolved_cache = (
        resolve_path(cache_dir)
        if cache_dir is not None
        else resolve_path("data/raw/hf_cache")
    )
    resolved_cache.mkdir(parents=True, exist_ok=True)

    auth_token = token if token is not None else (settings.hf_token or None)
    logger.info(
        "Loading Hugging Face dataset '%s' (cache_dir=%s)...",
        cfg.dataset.hf_repo,
        resolved_cache,
    )
    ds = load_dataset(
        cfg.dataset.hf_repo,
        cache_dir=str(resolved_cache),
        token=auth_token,
    )
    if not isinstance(ds, DatasetDict):
        raise TypeError(f"Expected DatasetDict from {cfg.dataset.hf_repo}, got {type(ds).__name__}")
    return ds


def get_dataset_features_summary(ds: DatasetDict) -> dict[str, Any]:
    """Extract serializable Hugging Face feature schema details for auditing."""
    summary: dict[str, Any] = {}
    for split_name, split_ds in ds.items():
        split_features: dict[str, Any] = {}
        for col_name, feat in split_ds.features.items():
            feat_info: dict[str, Any] = {"type": repr(feat)}
            if hasattr(feat, "feature") and hasattr(feat.feature, "names"):
                feat_info["names"] = list(feat.feature.names)
                feat_info["num_classes"] = len(feat.feature.names)
            elif hasattr(feat, "names"):
                feat_info["names"] = list(feat.names)
                feat_info["num_classes"] = len(feat.names)
            split_features[col_name] = feat_info
        summary[split_name] = {
            "num_rows": len(split_ds),
            "columns": list(split_ds.column_names),
            "features": split_features,
        }
    return summary
