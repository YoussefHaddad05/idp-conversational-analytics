"""Unit tests for Phase 1 handoff loaders, Vocabulary, class weights, and image linkage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from idp_analytics.config import resolve_path
from idp_analytics.data.download import load_fatura2_dataset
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

    # "TOTAL" appears twice (in vocab); "EUR" and "UnseenVendor" appear < 2 times -> UNK
    encoded = vocab.encode_words(["TOTAL", "EUR", "UnseenVendor"])
    assert encoded[0] >= 2
    assert encoded[1] == Vocabulary.UNK_ID
    assert encoded[2] == Vocabulary.UNK_ID

    char_ids = vocab.encode_chars(["TOTAL", "?"], max_word_len=4)
    assert len(char_ids[0]) == 4  # truncated to max_word_len
    assert char_ids[1] == [Vocabulary.UNK_ID]  # '?' was not in train_seqs


@pytest.mark.unit
def test_invoice_sequence_dataset_and_collate_shapes() -> None:
    tokens_list = [
        ["INVOICE", "TOTAL", "828.69"],
        ["Date", "23-Jan-2002"],
    ]
    label_ids_list = [
        [0, 3, 4],
        [7, 8],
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
    assert batch["char_ids"].shape == (2, 3, len("23-Jan-2002"))
    assert batch["lengths"].tolist() == [3, 2]

    # Second sample has length 2 -> index 2 must be masked & padded
    assert batch["attention_mask"][0].tolist() == [True, True, True]
    assert batch["attention_mask"][1].tolist() == [True, True, False]
    assert batch["word_ids"][1, 2].item() == Vocabulary.PAD_ID
    assert batch["char_ids"][1, 2].sum().item() == 0
    assert batch["label_ids"][0].tolist() == [0, 3, 4]
    assert batch["label_ids"][1, :2].tolist() == [7, 8]


@pytest.mark.unit
def test_compute_class_weights_synthetic_and_real(tmp_path: Path) -> None:
    # Synthetic skewed parquet
    syn_path = tmp_path / "train_syn.parquet"
    df_syn = pd.DataFrame(
        {
            "label_ids": [
                [0] * 50 + [1, 3, 4],
                [0] * 50 + [3, 4, 7],
            ]
        }
    )
    df_syn.to_parquet(syn_path, index=False)
    w_syn = compute_class_weights(syn_path, num_labels=21, max_weight=10.0)
    assert w_syn.shape == (21,)
    assert torch.isfinite(w_syn).all()
    assert (w_syn > 0).all()
    assert (w_syn <= 10.0).all()
    assert w_syn[0] < w_syn[1]  # O weighted lower than rare entity tag 1

    # Real train.parquet check if generated locally
    real_train = resolve_path("data/processed/train.parquet")
    if real_train.exists():
        w_real = compute_class_weights(real_train, num_labels=21, max_weight=10.0)
        assert w_real.shape == (21,)
        assert torch.isfinite(w_real).all()
        assert (w_real > 0).all()
        assert (w_real <= 10.0).all()
        # O (0) must be weighted strictly lower than rare entity tags (e.g. B-SELLER_SITE=1, B-BILL_TO=15)
        assert w_real[0] < w_real[1]
        assert w_real[0] < w_real[15]


@pytest.mark.unit
def test_load_text_split_and_layoutlmv3_hf_image_linkage() -> None:
    train_parquet = resolve_path("data/processed/train.parquet")
    test_parquet = resolve_path("data/processed/test.parquet")
    if not (train_parquet.exists() and test_parquet.exists()):
        pytest.skip("Processed Parquets not found locally; skipping HF linkage verification.")

    sample_ids, tokens, bboxes, bio_tags, label_ids = load_text_split("train", split_mode="inter")
    assert len(sample_ids) == 7200
    assert len(tokens[0]) == len(bboxes[0]) == len(bio_tags[0]) == len(label_ids[0])

    hf_ds = load_fatura2_dataset()
    # Verify 5 sampled rows across both train (3) and test (2) splits
    train_lvm = LayoutLMv3RawDataset(split_name="train", split_mode="inter", hf_dataset=hf_ds)
    test_lvm = LayoutLMv3RawDataset(split_name="test", split_mode="inter", hf_dataset=hf_ds)

    sampled = [train_lvm[0], train_lvm[500], train_lvm[3500], test_lvm[0], test_lvm[700]]
    for item in sampled:
        orig = hf_ds[item["hf_split"]][item["hf_row_idx"]]
        assert str(orig["id"]) == item["hf_id"]
        assert item["image"].size == (595, 841)
        assert orig["image"].size == (595, 841)
        assert len(item["tokens"]) == len(item["bboxes"]) == len(item["label_ids"])
