"""Box-boundary BIO conversion, IOB2 validation, and frozen 25-tag label vocabulary."""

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
    placeholder_tokens: Sequence[str] = ("", "*"),
    placeholder_tag_ids: Sequence[int] = (0,),
) -> tuple[list[str], list[list[int]], list[int]]:
    """Remove ignored tags, empty transcripts, and placeholder strings while keeping alignment."""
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


def expand_boxes_to_word_bio(
    box_texts: Sequence[str],
    box_bboxes: Sequence[Sequence[int]],
    box_labels: Sequence[int],
    raw_tag_to_entity: Mapping[int, str],
    o_tag: str = "O",
) -> tuple[list[str], list[list[int]], list[str]]:
    """Expand reading-order sorted boxes into word-level IOB2 tokens without merging boxes.

    Each non-O box initiates a fresh `B-<ENTITY>` on its first word and `I-<ENTITY>` on
    subsequent words inside the same box so adjacent boxes of the same class (e.g., stacked
    `PROD_ITEM` or `PROD_PRICE` rows) remain distinct spans in strict `seqeval` evaluation.
    """
    n_boxes = len(box_texts)
    if len(box_bboxes) != n_boxes or len(box_labels) != n_boxes:
        raise ValueError("box_texts, box_bboxes, and box_labels must have identical lengths.")

    out_tokens: list[str] = []
    out_bboxes: list[list[int]] = []
    out_bio: list[str] = []

    for text, box, raw_lbl in zip(box_texts, box_bboxes, box_labels, strict=True):
        lbl_id = int(raw_lbl)
        if lbl_id not in raw_tag_to_entity:
            raise KeyError(f"Unknown raw label ID {lbl_id} not in raw_tag_to_entity.")
        words = str(text).strip().split()
        if not words:
            continue
        entity = str(raw_tag_to_entity[lbl_id])
        box_coords = [int(c) for c in box]
        for w_idx, word in enumerate(words):
            out_tokens.append(word)
            out_bboxes.append(list(box_coords))
            if entity == o_tag:
                out_bio.append(o_tag)
            elif w_idx == 0:
                out_bio.append(f"B-{entity}")
            else:
                out_bio.append(f"I-{entity}")

    return out_tokens, out_bboxes, out_bio


def validate_bio_sequence(bio_tags: Sequence[str], o_tag: str = "O") -> list[int]:
    """Return indices with invalid IOB2 transitions (empty list means 100% valid)."""
    invalid_indices: list[int] = []
    for idx, tag in enumerate(bio_tags):
        if tag == o_tag:
            continue
        if tag.startswith("B-"):
            continue
        if tag.startswith("I-"):
            entity = tag[2:]
            if idx == 0:
                invalid_indices.append(idx)
                continue
            prev = bio_tags[idx - 1]
            if prev not in (f"B-{entity}", f"I-{entity}"):
                invalid_indices.append(idx)
            continue
        invalid_indices.append(idx)
    return invalid_indices


def convert_tags_to_bio(
    ner_tags: Sequence[int],
    raw_tag_to_entity: Mapping[int, str],
    o_tag: str = "O",
) -> list[str]:
    """Convert contiguous raw integer entity tags into strict IOB2 label sequences."""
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
    placeholder_tag_ids: Sequence[int] = (0,),
    o_tag: str = "O",
) -> dict[str, Any]:
    """Build deterministic frozen IOB2 label vocabulary (`label2id`, `id2label`, `entity_types`)."""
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
