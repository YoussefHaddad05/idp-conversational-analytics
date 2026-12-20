"""Unit tests for Phase 1 data pipeline, reading-order sorting, BIO conversion, and splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from idp_analytics.config import load_dataset_config
from idp_analytics.data.bio_converter import (
    build_label_vocab,
    convert_tags_to_bio,
    filter_placeholder_tokens,
)
from idp_analytics.data.reading_order import normalize_bboxes, sort_reading_order
from idp_analytics.data.splitter import build_inter_splits, build_intra_splits
from idp_analytics.schemas import DocumentTokens


@pytest.mark.unit
def test_reading_order_multiline_and_two_column() -> None:
    # Out-of-order two-column + multi-line document in [0, 1000] space:
    # Line 1 (y ~ 100): Left="INVOICE" (x=50), Right="2026-01-01" (x=600)
    # Line 2 (y ~ 200): Left="Seller:" (x=50), Right="Total:" (x=600), "500" (x=700)
    tokens = ["Total:", "2026-01-01", "500", "Seller:", "INVOICE"]
    bboxes = [
        [600, 190, 680, 212],
        [600, 92, 750, 114],
        [700, 192, 760, 214],
        [50, 188, 140, 210],
        [50, 90, 150, 112],
    ]
    ner_tags = [1, 3, 1, 6, 13]

    sorted_doc = sort_reading_order(
        tokens=tokens,
        bboxes=bboxes,
        ner_tags=ner_tags,
        line_y_tolerance=12,
        already_normalized=True,
    )

    assert sorted_doc.tokens == ["INVOICE", "2026-01-01", "Seller:", "Total:", "500"]
    assert sorted_doc.ner_tags == [13, 3, 6, 1, 1]
    assert sorted_doc.bboxes == [
        [50, 90, 150, 112],
        [600, 92, 750, 114],
        [50, 188, 140, 210],
        [600, 190, 680, 212],
        [700, 192, 760, 214],
    ]


@pytest.mark.unit
def test_reading_order_preserves_word_order_on_shared_region_bbox() -> None:
    shared_box = [313, 124, 502, 208]
    tokens = ["Buyer", "Alexander", "Williams", "TOTAL", "100"]
    bboxes = [shared_box, shared_box, shared_box, [400, 500, 450, 520], [460, 500, 510, 520]]
    ner_tags = [5, 5, 5, 1, 1]

    # Place TOTAL first so sorting moves Buyer block ahead while keeping Buyer word order intact
    shuffled_tokens = ["TOTAL", "100", "Buyer", "Alexander", "Williams"]
    shuffled_boxes = [bboxes[3], bboxes[4], shared_box, shared_box, shared_box]
    shuffled_tags = [1, 1, 5, 5, 5]

    sorted_doc = sort_reading_order(
        tokens=shuffled_tokens,
        bboxes=shuffled_boxes,
        ner_tags=shuffled_tags,
        image_size=(595, 841),
        already_normalized=False,
    )

    assert sorted_doc.tokens == tokens
    assert sorted_doc.ner_tags == ner_tags
    for box in sorted_doc.bboxes:
        assert all(0 <= c <= 1000 for c in box)
        assert box[0] <= box[2] and box[1] <= box[3]


@pytest.mark.unit
def test_normalize_bboxes_clamps_overflow() -> None:
    boxes = [[-5, 10, 639, 850]]
    norm = normalize_bboxes(boxes, image_size=(595, 841), bbox_scale=1000)
    assert norm == [[0, 12, 1000, 1000]]


@pytest.mark.unit
def test_bio_conversion_and_placeholder_filtering() -> None:
    tokens = ["logo", "TOTAL", "100", "EUR", "Acme", "   ", "table", "Terms"]
    bboxes = [[0, 0, 10, 10]] * len(tokens)
    raw_tags = [11, 1, 1, 1, 6, 13, 10, 13]

    kept_toks, kept_boxes, kept_tags = filter_placeholder_tokens(tokens, bboxes, raw_tags)
    assert kept_toks == ["TOTAL", "100", "EUR", "Acme", "Terms"]
    assert len(kept_boxes) == 5
    assert kept_tags == [1, 1, 1, 6, 13]

    cfg = load_dataset_config()
    bio = convert_tags_to_bio(kept_tags, cfg.preprocessing.raw_tag_to_entity, o_tag="O")
    assert bio == ["B-TOTAL", "I-TOTAL", "I-TOTAL", "B-SELLER_NAME", "O"]

    vocab = build_label_vocab(cfg.preprocessing.raw_tag_to_entity)
    assert "B-TABLE" not in vocab["label2id"]
    assert "B-LOGO" not in vocab["label2id"]
    assert vocab["label2id"]["O"] == 0
    assert all(tag in vocab["label2id"] for tag in bio)

    with pytest.raises(KeyError):
        convert_tags_to_bio([999], cfg.preprocessing.raw_tag_to_entity)


@pytest.mark.unit
def test_split_integrity_intra_and_inter() -> None:
    # Synthetic 10 templates x 10 docs = 100 docs (70 train / 10 val / 20 test)
    records = []
    for t_idx in range(10):
        hf_split = "test" if t_idx >= 8 else "train"
        for i in range(10):
            records.append(
                {
                    "sample_id": f"{hf_split}_{t_idx * 10 + i}",
                    "template_id": f"T{t_idx:02d}",
                    "hf_split": hf_split,
                }
            )

    intra = build_intra_splits(records, train_size=70, val_size=10, test_size=20, seed=42)
    assert set(intra["train"]).isdisjoint(intra["val"])
    assert set(intra["train"]).isdisjoint(intra["test"])
    assert set(intra["val"]).isdisjoint(intra["test"])
    assert len(intra["train"]) + len(intra["val"]) + len(intra["test"]) == 100

    inter = build_inter_splits(
        records,
        val_templates_count=2,
        test_templates_count=2,
        seed=42,
        preserve_hf_test=True,
    )
    assert set(inter["train"]).isdisjoint(inter["val"])
    assert set(inter["train"]).isdisjoint(inter["test"])
    assert set(inter["val"]).isdisjoint(inter["test"])

    tr_tpls = set(inter["templates_by_split"]["train"])
    va_tpls = set(inter["templates_by_split"]["val"])
    te_tpls = set(inter["templates_by_split"]["test"])
    assert tr_tpls.isdisjoint(va_tpls)
    assert tr_tpls.isdisjoint(te_tpls)
    assert va_tpls.isdisjoint(te_tpls)
    assert te_tpls == {"T08", "T09"}


@pytest.mark.unit
def test_document_tokens_schema_validation_from_processed() -> None:
    cfg = load_dataset_config()
    sample_doc = sort_reading_order(
        tokens=["TOTAL", "828.69", "EUR"],
        bboxes=[[400, 500, 500, 530], [400, 500, 500, 530], [400, 500, 500, 530]],
        ner_tags=[1, 1, 1],
        image_size=(595, 841),
    )
    contract = DocumentTokens(
        source="fatura2",
        ingestion_mode="dataset",
        tokens=sample_doc.tokens,
        bboxes=sample_doc.bboxes,
    )
    assert contract.raw_text == "TOTAL 828.69 EUR"

    # If prepare_data.py has already run, validate a real processed record against DocumentTokens
    parquet_path = Path(cfg.outputs.processed_train)
    if parquet_path.exists():
        import pandas as pd

        df = pd.read_parquet(parquet_path).head(5)
        for _, row in df.iterrows():
            doc = DocumentTokens(
                filename=f"{row['sample_id']}.jpg",
                source="fatura2",
                ingestion_mode="dataset",
                tokens=[str(t) for t in row["tokens"]],
                bboxes=[[int(c) for c in b] for b in row["bboxes"]],
            )
            assert len(doc.tokens) == int(row["num_tokens"])
