"""Unit tests for WildReceipt handoff loaders, Vocabulary, class weights, and image linkage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from idp_analytics.config import resolve_path
from idp_analytics.data.pytorch_dataset import (
    InvoiceSequenceDataset,
    LayoutLMv3RawDataset,
    Vocabulary,
    collate_sequence_batch,
    compute_class_weights,
    load_text_split,
)


@pytest.mark.unit
def test_vocabulary_padding_and_oov() -> None:
    train_seqs = [
        ["TOTAL", "828.69", "EUR"],
        ["TOTAL", "100.00", "USD"],
    ]
    vocab = Vocabulary.from_tokens(train_seqs, min_freq=2)

    assert vocab.word_vocab[Vocabulary.PAD_TOKEN] == 0
    assert vocab.word_vocab[Vocabulary.UNK_TOKEN] == 1
    assert vocab.char_vocab[Vocabulary.PAD_TOKEN] == 0
    assert vocab.char_vocab[Vocabulary.UNK_TOKEN] == 1

    encoded = vocab.encode_words(["TOTAL", "EUR", "UnseenVendor"])
    assert encoded[0] >= 2
    assert encoded[1] == Vocabulary.UNK_ID
    assert encoded[2] == Vocabulary.UNK_ID

    char_ids = vocab.encode_chars(["TOTAL", "?"], max_word_len=4)
    assert len(char_ids[0]) == 4
    assert char_ids[1] == [Vocabulary.UNK_ID]


@pytest.mark.unit
def test_invoice_sequence_dataset_and_collate_shapes() -> None:
    tokens_list = [
        ["TOTAL", "$28.69", "Date"],
        ["Coffee", "3.50"],
    ]
    label_ids_list = [
        [0, 23, 0],
        [11, 15],
    ]
    vocab = Vocabulary.from_tokens(tokens_list, min_freq=1)
    dataset = InvoiceSequenceDataset(
        tokens_list=tokens_list,
        label_ids_list=label_ids_list,
        vocab=vocab,
        sample_ids=["doc_a", "doc_b"],
        max_word_len=16,
    )

    assert len(dataset) == 2
    batch = collate_sequence_batch([dataset[0], dataset[1]])

    assert batch["sample_ids"] == ["doc_a", "doc_b"]
    assert batch["word_ids"].shape == (2, 3)
    assert batch["label_ids"].shape == (2, 3)
    assert batch["attention_mask"].shape == (2, 3)
    assert batch["char_ids"].shape == (2, 3, len("Coffee"))
    assert batch["lengths"].tolist() == [3, 2]

    assert batch["attention_mask"][0].tolist() == [True, True, True]
    assert batch["attention_mask"][1].tolist() == [True, True, False]
    assert batch["word_ids"][1, 2].item() == Vocabulary.PAD_ID
    assert batch["char_ids"][1, 2].sum().item() == 0


@pytest.mark.unit
def test_compute_class_weights_synthetic_and_real(tmp_path: Path) -> None:
    syn_path = tmp_path / "train_syn.parquet"
    df_syn = pd.DataFrame(
        {
            "label_ids": [
                [0] * 50 + [21, 23, 24],
                [0] * 50 + [23, 24, 7],
            ]
        }
    )
    df_syn.to_parquet(syn_path, index=False)
    w_syn = compute_class_weights(syn_path, num_labels=25, max_weight=10.0)
    assert w_syn.shape == (25,)
    assert torch.isfinite(w_syn).all()
    assert (w_syn > 0).all()
    assert (w_syn <= 10.0).all()
    assert w_syn[0] < w_syn[21]

    real_train = resolve_path("data/processed/train.parquet")
    if real_train.exists():
        w_real = compute_class_weights(real_train, max_weight=10.0)
        assert w_real.shape == (25,)
        assert torch.isfinite(w_real).all()
        assert (w_real > 0).all()
        assert (w_real <= 10.0).all()
        # O (0) must be weighted strictly lower than rare TIPS (21) and TOTAL (23)
        assert w_real[0] < w_real[21]
        assert w_real[0] < w_real[23]


@pytest.mark.unit
def test_load_text_split_and_layoutlmv3_image_linkage() -> None:
    train_parquet = resolve_path("data/processed/train.parquet")
    test_parquet = resolve_path("data/processed/test.parquet")
    raw_images = resolve_path("data/raw/wildreceipt/image_files")
    if not (train_parquet.exists() and test_parquet.exists() and raw_images.exists()):
        pytest.skip("Processed WildReceipt Parquets/images not found locally; skipping linkage test.")

    sample_ids, tokens, bboxes, bio_tags, label_ids = load_text_split("train", split_mode="official")
    assert len(sample_ids) == 1014
    assert len(tokens[0]) == len(bboxes[0]) == len(bio_tags[0]) == len(label_ids[0])

    train_lvm = LayoutLMv3RawDataset(split_name="train", split_mode="official")
    test_lvm = LayoutLMv3RawDataset(split_name="test", split_mode="official")
    assert len(train_lvm) == 1014
    assert len(test_lvm) == 472

    sampled = [train_lvm[0], train_lvm[250], train_lvm[900], test_lvm[0], test_lvm[400]]
    for item in sampled:
        assert item["image"].size == (item["width"], item["height"])
        assert len(item["tokens"]) == len(item["bboxes"]) == len(item["label_ids"])
