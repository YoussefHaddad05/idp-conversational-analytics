"""Deterministic intra-template and inter-template dataset split generator."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from idp_analytics.config import resolve_path


def compute_template_signature(
    bboxes: Sequence[Sequence[int]],
    ner_tags: Sequence[int],
    logo_tag_id: int = 11,
    table_tag_id: int = 10,
) -> tuple[Any, ...]:
    """Recover the underlying FATURA2 template fingerprint from logo & table geometry."""
    logo_boxes = tuple(
        tuple(int(c) for c in box)
        for box, tag in zip(bboxes, ner_tags, strict=True)
        if int(tag) == logo_tag_id
    )
    table_x = tuple(
        (int(box[0]), int(box[2]))
        for box, tag in zip(bboxes, ner_tags, strict=True)
        if int(tag) == table_tag_id
    )
    return (logo_boxes, table_x)


def assign_template_ids(
    records: Sequence[Mapping[str, Any]],
    logo_tag_id: int = 11,
    table_tag_id: int = 10,
) -> list[str]:
    """Assign canonical deterministic template IDs (T00..T49) to a sequence of raw records."""
    sigs = [
        compute_template_signature(
            bboxes=r["bboxes"],
            ner_tags=r["ner_tags"],
            logo_tag_id=logo_tag_id,
            table_tag_id=table_tag_id,
        )
        for r in records
    ]
    unique_sigs = sorted(set(sigs))
    sig_to_id = {sig: f"T{idx:02d}" for idx, sig in enumerate(unique_sigs)}
    return [sig_to_id[sig] for sig in sigs]


def build_intra_splits(
    records: Sequence[Mapping[str, Any]],
    train_size: int = 7200,
    val_size: int = 1400,
    test_size: int = 1400,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a stratified intra-template split across all templates.

    Each template is represented proportionally in train, val, and test.
    """
    total = len(records)
    if train_size + val_size + test_size != total:
        raise ValueError(
            f"Split sizes ({train_size}+{val_size}+{test_size}) must sum to {total}."
        )

    rng = random.Random(seed)
    by_template: dict[str, list[str]] = defaultdict(list)
    template_lookup: dict[str, str] = {}
    for rec in records:
        sid = str(rec["sample_id"])
        tpl = str(rec["template_id"])
        by_template[tpl].append(sid)
        template_lookup[sid] = tpl

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    val_ratio = val_size / total
    test_ratio = test_size / total

    for tpl in sorted(by_template):
        sids = sorted(by_template[tpl])
        rng.shuffle(sids)
        n = len(sids)
        n_val = round(n * val_ratio)
        n_test = round(n * test_ratio)
        n_train = n - n_val - n_test
        train_ids.extend(sids[:n_train])
        val_ids.extend(sids[n_train : n_train + n_val])
        test_ids.extend(sids[n_train + n_val :])

    train_ids.sort()
    val_ids.sort()
    test_ids.sort()

    _assert_disjoint_ids(train_ids, val_ids, test_ids)

    return {
        "protocol": "intra_template",
        "seed": seed,
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
            "total": total,
        },
        "templates_by_split": {
            "train": sorted({template_lookup[sid] for sid in train_ids}),
            "val": sorted({template_lookup[sid] for sid in val_ids}),
            "test": sorted({template_lookup[sid] for sid in test_ids}),
        },
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }


def build_inter_splits(
    records: Sequence[Mapping[str, Any]],
    val_templates_count: int = 7,
    test_templates_count: int = 7,
    seed: int = 42,
    preserve_hf_test: bool = True,
) -> dict[str, Any]:
    """Create a strict inter-template split with zero template overlap across splits.

    When `preserve_hf_test` is True and records include `hf_split`, HF's `test`
    templates are held out as `test`, `val_templates_count` distinct templates are
    sampled from HF `train` for `val`, and the remaining templates form `train`.
    """
    rng = random.Random(seed)
    by_template: dict[str, list[str]] = defaultdict(list)
    templates_by_hf_split: dict[str, set[str]] = defaultdict(set)
    template_tags: dict[str, set[int]] = defaultdict(set)

    for rec in records:
        sid = str(rec["sample_id"])
        tpl = str(rec["template_id"])
        by_template[tpl].append(sid)
        if "hf_split" in rec:
            templates_by_hf_split[str(rec["hf_split"])].add(tpl)
        if "ner_tags" in rec:
            template_tags[tpl].update(int(t) for t in rec["ner_tags"])

    all_templates = sorted(by_template.keys())
    if preserve_hf_test and "test" in templates_by_hf_split and "train" in templates_by_hf_split:
        hf_train_tpls = sorted(templates_by_hf_split["train"])
        hf_test_tpls = sorted(templates_by_hf_split["test"])
        if set(hf_train_tpls) & set(hf_test_tpls):
            raise ValueError("HF train and test splits unexpectedly share templates.")
        test_tpls = hf_test_tpls
        # Deterministically search candidate shuffles so val & train both cover all hf_train tags
        required_tags = set().union(*(template_tags[t] for t in hf_train_tpls)) if template_tags else set()
        val_tpls = []
        train_tpls = []
        for attempt in range(256):
            attempt_rng = random.Random(seed + attempt)
            candidate_val = list(hf_train_tpls)
            attempt_rng.shuffle(candidate_val)
            cand_val = sorted(candidate_val[:val_templates_count])
            cand_train = sorted(candidate_val[val_templates_count:])
            if not required_tags:
                val_tpls, train_tpls = cand_val, cand_train
                break
            val_cov = set().union(*(template_tags[t] for t in cand_val))
            train_cov = set().union(*(template_tags[t] for t in cand_train))
            if required_tags.issubset(val_cov) and required_tags.issubset(train_cov):
                val_tpls, train_tpls = cand_val, cand_train
                break
        else:
            candidate_val = list(hf_train_tpls)
            rng.shuffle(candidate_val)
            val_tpls = sorted(candidate_val[:val_templates_count])
            train_tpls = sorted(candidate_val[val_templates_count:])
    else:
        shuffled = list(all_templates)
        rng.shuffle(shuffled)
        test_tpls = sorted(shuffled[:test_templates_count])
        val_tpls = sorted(shuffled[test_templates_count : test_templates_count + val_templates_count])
        train_tpls = sorted(shuffled[test_templates_count + val_templates_count :])

    # Verify zero template overlap across all three splits
    if (set(train_tpls) & set(val_tpls)) or (set(train_tpls) & set(test_tpls)) or (
        set(val_tpls) & set(test_tpls)
    ):
        raise AssertionError("Template overlap detected in inter-template split!")

    train_ids = sorted(sid for tpl in train_tpls for sid in by_template[tpl])
    val_ids = sorted(sid for tpl in val_tpls for sid in by_template[tpl])
    test_ids = sorted(sid for tpl in test_tpls for sid in by_template[tpl])

    _assert_disjoint_ids(train_ids, val_ids, test_ids)

    return {
        "protocol": "inter_template",
        "seed": seed,
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
            "total": len(train_ids) + len(val_ids) + len(test_ids),
        },
        "templates_by_split": {
            "train": train_tpls,
            "val": val_tpls,
            "test": test_tpls,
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
