"""Deterministic stratified split generator for WildReceipt."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from idp_analytics.config import resolve_path


def build_wildreceipt_splits(
    records: Sequence[Mapping[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
    stratify_entities: Sequence[str] = ("TIPS", "PROD_QUANTITY", "TEL", "SUBTOTAL"),
    raw_tag_to_entity: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Keep official `test` untouched and split official `train` stratified on rare entities."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0.0, 1.0), got {val_ratio}")

    tag_map = raw_tag_to_entity or {}
    train_pool: list[Mapping[str, Any]] = []
    test_ids: list[str] = []

    for rec in records:
        sid = str(rec["sample_id"])
        split = str(rec["official_split"])
        if split == "test":
            test_ids.append(sid)
        elif split == "train":
            train_pool.append(rec)
        else:
            raise ValueError(f"Unexpected official_split {split!r} for sample {sid!r}")

    strata: dict[str, list[str]] = defaultdict(list)
    for rec in train_pool:
        sid = str(rec["sample_id"])
        raw_labels = rec.get("box_labels", rec.get("ner_tags", ()))
        present_entities = {tag_map.get(int(lbl), "O") for lbl in raw_labels}
        chosen = "_COMMON"
        for rare_ent in stratify_entities:
            if rare_ent in present_entities:
                chosen = rare_ent
                break
        strata[chosen].append(sid)

    rng = random.Random(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []

    for stratum in sorted(strata):
        sids = sorted(strata[stratum])
        rng.shuffle(sids)
        n_val = max(1, round(len(sids) * val_ratio)) if len(sids) > 1 else 0
        val_ids.extend(sids[:n_val])
        train_ids.extend(sids[n_val:])

    train_ids.sort()
    val_ids.sort()
    test_ids.sort()
    _assert_disjoint_ids(train_ids, val_ids, test_ids)

    return {
        "protocol": "wildreceipt_official",
        "split_mode": "official",
        "seed": seed,
        "val_ratio": val_ratio,
        "stratify_entities": list(stratify_entities),
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
            "total": len(train_ids) + len(val_ids) + len(test_ids),
        },
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }


def _assert_disjoint_ids(
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
) -> None:
    tr, va, te = set(train_ids), set(val_ids), set(test_ids)
    if (tr & va) or (tr & te) or (va & te):
        raise AssertionError("Sample ID overlap detected between splits!")


def save_splits_json(splits: Mapping[str, Any], path: str | Path) -> Path:
    """Write split IDs and metadata to JSON."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        json.dump(dict(splits), fh, indent=2)
    return resolved


def load_splits_json(path: str | Path) -> dict[str, Any]:
    """Load split IDs and metadata from JSON."""
    resolved = resolve_path(path)
    with resolved.open("r", encoding="utf-8") as fh:
        return json.load(fh)
