"""Unit tests for Phase 1 WildReceipt pipeline, quad collapse, box-boundary BIO, and splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from idp_analytics.config import load_dataset_config
from idp_analytics.data.bio_converter import (
    build_label_vocab,
    expand_boxes_to_word_bio,
    filter_placeholder_tokens,
    validate_bio_sequence,
)
from idp_analytics.data.download import collapse_quad_to_bbox
from idp_analytics.data.reading_order import normalize_bboxes, sort_reading_order
from idp_analytics.data.splitter import build_wildreceipt_splits
from idp_analytics.schemas import DocumentTokens


@pytest.mark.unit
def test_reading_order_multiline_and_two_column() -> None:
    # Out-of-order two-column + multi-line document in [0, 1000] space:
    # Line 1 (y ~ 100): Left="STORE" (x=50), Right="2026-01-01" (x=600)
    # Line 2 (y ~ 200): Left="Coffee" (x=50), Right="TOTAL" (x=600), "5.00" (x=700)
    tokens = ["TOTAL", "2026-01-01", "5.00", "Coffee", "STORE"]
    bboxes = [
        [600, 190, 680, 212],
        [600, 92, 750, 114],
        [700, 192, 760, 214],
        [50, 188, 140, 210],
        [50, 90, 150, 112],
    ]
    ner_tags = [24, 7, 23, 11, 1]

    sorted_doc = sort_reading_order(
        tokens=tokens,
        bboxes=bboxes,
        ner_tags=ner_tags,
        line_y_tolerance=12,
        already_normalized=True,
    )

    assert sorted_doc.tokens == ["STORE", "2026-01-01", "Coffee", "TOTAL", "5.00"]
    assert sorted_doc.ner_tags == [1, 7, 11, 24, 23]


@pytest.mark.unit
def test_collapse_quad_to_bbox_and_normalize() -> None:
    # WildReceipt polygon quad where vertices start bottom-left and exceed width/height slightly
    quad = [550.0, 190.0, 937.0, 190.0, 937.0, 104.0, 550.0, 104.0]
    collapsed = collapse_quad_to_bbox(quad, width=1000, height=200)
    assert collapsed == [550, 104, 937, 190]

    # Clamping negative or overflowing coordinates
    clamped = collapse_quad_to_bbox([-10, -5, 610, -5, 610, 860, -10, 860], width=600, height=850)
    assert clamped == [0, 0, 600, 850]

    norm = normalize_bboxes([collapsed], image_size=(1000, 200), bbox_scale=1000)
    assert norm == [[550, 520, 937, 950]]
    for c in norm[0]:
        assert 0 <= c <= 1000


@pytest.mark.unit
def test_adjacent_same_entity_boxes_stay_distinct_spans() -> None:
    cfg = load_dataset_config()
    # Two stacked PROD_ITEM boxes and two stacked PROD_PRICE boxes must NEVER merge
    box_texts = ["Iced Latte", "Almond Croissant", "$4.50", "$3.75"]
    box_bboxes = [
        [50, 300, 400, 330],
        [50, 340, 450, 370],
        [750, 300, 900, 330],
        [750, 340, 900, 370],
    ]
    box_labels = [11, 11, 15, 15]

    tokens, bboxes, bio_tags = expand_boxes_to_word_bio(
        box_texts=box_texts,
        box_bboxes=box_bboxes,
        box_labels=box_labels,
        raw_tag_to_entity=cfg.preprocessing.raw_tag_to_entity,
        o_tag="O",
    )
    assert tokens == ["Iced", "Latte", "Almond", "Croissant", "$4.50", "$3.75"]
    assert bio_tags == [
        "B-PROD_ITEM",
        "I-PROD_ITEM",
        "B-PROD_ITEM",
        "I-PROD_ITEM",
        "B-PROD_PRICE",
        "B-PROD_PRICE",
    ]
    assert bboxes[0] == bboxes[1] == [50, 300, 400, 330]
    assert bboxes[2] == bboxes[3] == [50, 340, 450, 370]
    assert validate_bio_sequence(bio_tags) == []


@pytest.mark.unit
def test_keys_ignore_others_and_placeholders_map_to_o() -> None:
    cfg = load_dataset_config()
    vocab = build_label_vocab(
        cfg.preprocessing.raw_tag_to_entity,
        placeholder_tag_ids=cfg.preprocessing.drop_tag_ids,
        o_tag=cfg.preprocessing.o_tag,
    )
    assert vocab["num_labels"] == 25
    assert len(vocab["entity_types"]) == 12
    assert vocab["label2id"]["O"] == 0
    assert list(range(25)) == [vocab["label2id"][lbl] for lbl in vocab["labels"]]

    # Raw labels: 0=Ignore, 2=Store_name_key, 1=Store_name_value, 24=Total_key, 23=Total_value, 25=Others
    kept_toks, kept_boxes, kept_tags = filter_placeholder_tokens(
        ["secret", "*", "Trader Joes", "TOTAL:", "$18.42", "Thank you", "   "],
        [[0, 0, 10, 10]] * 7,
        [0, 25, 1, 24, 23, 25, 25],
    )
    assert kept_toks == ["Trader Joes", "TOTAL:", "$18.42", "Thank you"]
    assert kept_tags == [1, 24, 23, 25]

    tokens, _, bio_tags = expand_boxes_to_word_bio(
        kept_toks,
        kept_boxes,
        kept_tags,
        raw_tag_to_entity=cfg.preprocessing.raw_tag_to_entity,
    )
    assert tokens == ["Trader", "Joes", "TOTAL:", "$18.42", "Thank", "you"]
    assert bio_tags == ["B-STORE_NAME", "I-STORE_NAME", "O", "B-TOTAL", "O", "O"]
    assert validate_bio_sequence(bio_tags) == []


@pytest.mark.unit
def test_split_integrity_wildreceipt() -> None:
    cfg = load_dataset_config()
    records = []
    for i in range(40):
        labels = [1, 11, 15, 23]
        if i % 5 == 0:
            labels.append(21)  # TIPS
        elif i % 3 == 0:
            labels.append(13)  # PROD_QUANTITY
        records.append(
            {
                "sample_id": f"train_{i:04d}",
                "official_split": "train",
                "box_labels": labels,
            }
        )
    for i in range(15):
        records.append(
            {
                "sample_id": f"test_{i:04d}",
                "official_split": "test",
                "box_labels": [1, 23],
            }
        )

    splits = build_wildreceipt_splits(
        records,
        val_ratio=0.2,
        seed=42,
        stratify_entities=cfg.splits.stratify_entities,
        raw_tag_to_entity=cfg.preprocessing.raw_tag_to_entity,
    )
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])
    assert len(splits["test"]) == 15
    assert len(splits["train"]) + len(splits["val"]) == 40
    # Rare TIPS class (8 train docs) must be represented in both train and val
    tips_ids = {f"train_{i:04d}" for i in range(40) if i % 5 == 0}
    assert len(tips_ids & set(splits["val"])) >= 1
    assert len(tips_ids & set(splits["train"])) >= 1


@pytest.mark.unit
def test_document_tokens_schema_validation_from_processed() -> None:
    cfg = load_dataset_config()
    sample_doc = sort_reading_order(
        tokens=["TOTAL", "$42.10"],
        bboxes=[[400, 500, 480, 530], [500, 500, 580, 530]],
        ner_tags=[24, 23],
        image_size=(600, 800),
    )
    contract = DocumentTokens(
        source="wildreceipt",
        ingestion_mode="dataset",
        tokens=sample_doc.tokens,
        bboxes=sample_doc.bboxes,
    )
    assert contract.raw_text == "TOTAL $42.10"

    parquet_path = Path(cfg.outputs.processed_train)
    if parquet_path.exists():
        import pandas as pd

        df = pd.read_parquet(parquet_path).head(5)
        for _, row in df.iterrows():
            doc = DocumentTokens(
                filename=str(row["image_path"]),
                source="wildreceipt",
                ingestion_mode="dataset",
                tokens=[str(t) for t in row["tokens"]],
                bboxes=[[int(c) for c in b] for b in row["bboxes"]],
            )
            assert len(doc.tokens) == int(row["num_tokens"])
