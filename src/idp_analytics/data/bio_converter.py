"""Placeholder filtering, strict BIO tag conversion, and frozen label vocabulary."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from idp_analytics.config import resolve_path


def filter_placeholder_tokens(
    tokens: Sequence[str],
    bboxes: Sequence[Sequence[int]],
    ner_tags: Sequence[int],
    placeholder_tokens: Sequence[str] = ("table", "logo"),
    placeholder_tag_ids: Sequence[int] = (10, 11),
) -> tuple[list[str], list[list[int]], list[int]]:
    """Remove non-text structural placeholders and empty tokens while keeping alignment."""
    n_tokens = len(tokens)
    if len(bboxes) != n_tokens or len(ner_tags) != n_tokens:
        raise ValueError("tokens, bboxes, and ner_tags must have identical lengths.")

    placeholder_token_set = {t.strip().lower() for t in placeholder_tokens}
    placeholder_tag_set = {int(t) for t in placeholder_tag_ids}

    kept_tokens: list[str] = []
    kept_bboxes: list[list[int]] = []
    kept_tags: list[int] = []

    for tok, box, tag in zip(tokens, bboxes, ner_tags, strict=True):
        cleaned = str(tok).strip()
        if not cleaned:
            continue
        if int(tag) in placeholder_tag_set:
            continue
        if cleaned.lower() in placeholder_token_set:
            continue
        kept_tokens.append(str(tok))
        kept_bboxes.append([int(c) for c in box])
        kept_tags.append(int(tag))

    return kept_tokens, kept_bboxes, kept_tags


def convert_tags_to_bio(
    ner_tags: Sequence[int],
    raw_tag_to_entity: Mapping[int, str],
    o_tag: str = "O",
) -> list[str]:
    """Convert contiguous raw integer entity tags into strict BIO label sequences.

    Args:
        ner_tags: Sequence of integer entity IDs in reading order.
        raw_tag_to_entity: Mapping from integer tag ID to entity name (or `o_tag`).
        o_tag: Outside label string (default `"O"`).

    Returns:
        List of BIO tag strings (`B-<ENTITY>`, `I-<ENTITY>`, or `O`).
    """
    bio_tags: list[str] = []
    prev_entity: str | None = None

    for raw_tag in ner_tags:
        tag_id = int(raw_tag)
        if tag_id not in raw_tag_to_entity:
            raise KeyError(f"Unknown raw ner_tag ID {tag_id} not in raw_tag_to_entity.")
        entity = raw_tag_to_entity[tag_id]
        if entity == o_tag:
            bio_tags.append(o_tag)
            prev_entity = None
        elif entity != prev_entity:
            bio_tags.append(f"B-{entity}")
            prev_entity = entity
        else:
            bio_tags.append(f"I-{entity}")

    return bio_tags


def build_label_vocab(
    raw_tag_to_entity: Mapping[int, str],
    placeholder_tag_ids: Sequence[int] = (10, 11),
    o_tag: str = "O",
) -> dict[str, Any]:
    """Build deterministic frozen BIO label vocabulary (`label2id`, `id2label`, `entity_types`)."""
    placeholder_set = {int(t) for t in placeholder_tag_ids}
    entity_types: list[str] = []
    for tag_id in sorted(raw_tag_to_entity):
        if tag_id in placeholder_set:
            continue
        entity = raw_tag_to_entity[tag_id]
        if entity == o_tag or entity in entity_types:
            continue
        entity_types.append(entity)

    labels: list[str] = [o_tag]
    for entity in entity_types:
        labels.append(f"B-{entity}")
        labels.append(f"I-{entity}")

    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {str(idx): label for idx, label in enumerate(labels)}

    return {
        "o_tag": o_tag,
        "num_labels": len(labels),
        "entity_types": entity_types,
        "labels": labels,
        "label2id": label2id,
        "id2label": id2label,
    }


def save_labels_json(vocab: Mapping[str, Any], path: str | Path = "configs/labels.json") -> Path:
    """Persist frozen BIO label vocabulary to JSON."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        json.dump(dict(vocab), fh, indent=2)
    return resolved


def load_labels_json(path: str | Path = "configs/labels.json") -> dict[str, Any]:
    """Load frozen BIO label vocabulary from JSON."""
    resolved = resolve_path(path)
    with resolved.open("r", encoding="utf-8") as fh:
        return json.load(fh)
