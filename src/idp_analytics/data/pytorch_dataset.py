"""PyTorch datasets, vocabularies, and split loaders for all 6 benchmark models.

Provides a unified, zero-leakage handoff layer from Phase 1 processed Parquets
to:
- HMM & BERT (`load_text_split`)
- BiRNN, BiLSTM-CRF, BiGRU-CRF (`Vocabulary`, `InvoiceSequenceDataset`, `collate_sequence_batch`)
- LayoutLMv3 (`LayoutLMv3RawDataset` joining tokens/bboxes/labels with HF PIL images)
- Class-imbalance mitigation (`compute_class_weights` strictly from train)
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import torch
from torch.utils.data import Dataset

from idp_analytics.config import DatasetConfig, load_dataset_config, resolve_path
from idp_analytics.data.download import load_fatura2_dataset
from idp_analytics.data.splitter import load_splits_json

SplitName = Literal["train", "val", "test"]
SplitMode = Literal["inter", "intra"]


class Vocabulary:
    """Word and character vocabulary fitted strictly on training token sequences."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, min_freq: int = 1, lowercase_words: bool = False) -> None:
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")
        self.min_freq = min_freq
        self.lowercase_words = lowercase_words
        self.word_vocab: dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        self.char_vocab: dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        self.id_to_word: dict[int, str] = {
            self.PAD_ID: self.PAD_TOKEN,
            self.UNK_ID: self.UNK_TOKEN,
        }
        self.id_to_char: dict[int, str] = {
            self.PAD_ID: self.PAD_TOKEN,
            self.UNK_ID: self.UNK_TOKEN,
        }

    def _norm_word(self, token: str) -> str:
        return token.lower() if self.lowercase_words else token

    def fit(self, token_sequences: Iterable[Sequence[str]]) -> Vocabulary:
        """Fit word and character vocabularies strictly on training sequences."""
        word_counts: Counter[str] = Counter()
        char_counts: Counter[str] = Counter()

        for seq in token_sequences:
            for tok in seq:
                w = self._norm_word(str(tok))
                word_counts[w] += 1
                for ch in str(tok):
                    char_counts[ch] += 1

        self.word_vocab = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        for word, count in sorted(word_counts.items()):
            if count >= self.min_freq and word not in self.word_vocab:
                self.word_vocab[word] = len(self.word_vocab)

        self.char_vocab = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        for ch in sorted(char_counts):
            if ch not in self.char_vocab:
                self.char_vocab[ch] = len(self.char_vocab)

        self.id_to_word = {idx: tok for tok, idx in self.word_vocab.items()}
        self.id_to_char = {idx: ch for ch, idx in self.char_vocab.items()}
        return self

    @classmethod
    def from_tokens(
        cls,
        token_sequences: Iterable[Sequence[str]],
        min_freq: int = 1,
        lowercase_words: bool = False,
    ) -> Vocabulary:
        """Construct and fit a Vocabulary directly from training token sequences."""
        return cls(min_freq=min_freq, lowercase_words=lowercase_words).fit(token_sequences)

    @classmethod
    def from_parquet(
        cls,
        train_parquet_path: str | Path = "data/processed/train.parquet",
        min_freq: int = 1,
        lowercase_words: bool = False,
    ) -> Vocabulary:
        """Fit a Vocabulary strictly from a training Parquet file."""
        resolved = resolve_path(train_parquet_path)
        df = pd.read_parquet(resolved, columns=["tokens"])
        return cls.from_tokens(
            df["tokens"].tolist(),
            min_freq=min_freq,
            lowercase_words=lowercase_words,
        )

    @property
    def num_words(self) -> int:
        return len(self.word_vocab)

    @property
    def num_chars(self) -> int:
        return len(self.char_vocab)

    def __len__(self) -> int:
        return len(self.word_vocab)

    def encode_words(self, tokens: Sequence[str]) -> list[int]:
        """Map tokens to integer word IDs using UNK_ID for unseen words."""
        return [
            self.word_vocab.get(self._norm_word(str(tok)), self.UNK_ID)
            for tok in tokens
        ]

    def encode_chars(self, tokens: Sequence[str], max_word_len: int = 32) -> list[list[int]]:
        """Map each token into a list of character IDs truncated to `max_word_len`."""
        encoded: list[list[int]] = []
        for tok in tokens:
            chars = [
                self.char_vocab.get(ch, self.UNK_ID)
                for ch in str(tok)[:max_word_len]
            ]
            if not chars:
                chars = [self.UNK_ID]
            encoded.append(chars)
        return encoded

    def save(self, path: str | Path) -> Path:
        """Persist vocabulary JSON to disk."""
        resolved = resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_freq": self.min_freq,
            "lowercase_words": self.lowercase_words,
            "word_vocab": self.word_vocab,
            "char_vocab": self.char_vocab,
        }
        with resolved.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        return resolved

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        """Load a previously saved vocabulary JSON."""
        resolved = resolve_path(path)
        with resolved.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        vocab = cls(
            min_freq=int(payload["min_freq"]),
            lowercase_words=bool(payload["lowercase_words"]),
        )
        vocab.word_vocab = {str(k): int(v) for k, v in payload["word_vocab"].items()}
        vocab.char_vocab = {str(k): int(v) for k, v in payload["char_vocab"].items()}
        vocab.id_to_word = {idx: tok for tok, idx in vocab.word_vocab.items()}
        vocab.id_to_char = {idx: ch for ch, idx in vocab.char_vocab.items()}
        return vocab


def _load_split_dataframe(
    split_name: SplitName,
    split_mode: SplitMode = "inter",
    dataset_config: DatasetConfig | None = None,
) -> pd.DataFrame:
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"split_name must be 'train', 'val', or 'test', got {split_name!r}")
    if split_mode not in {"inter", "intra"}:
        raise ValueError(f"split_mode must be 'inter' or 'intra', got {split_mode!r}")

    cfg = dataset_config or load_dataset_config()

    if split_mode == "inter":
        split_map = {
            "train": cfg.outputs.processed_train,
            "val": cfg.outputs.processed_val,
            "test": cfg.outputs.processed_test,
        }
        candidate = resolve_path(split_map[split_name])
        if candidate.exists():
            return pd.read_parquet(candidate)

    all_path = resolve_path(cfg.outputs.processed_all)
    df_all = pd.read_parquet(all_path)
    splits_path = cfg.splits.inter_path if split_mode == "inter" else cfg.splits.intra_path
    splits_data = load_splits_json(splits_path)
    target_ids: list[str] = [str(sid) for sid in splits_data[split_name]]

    df_indexed = df_all.set_index("sample_id", drop=False)
    return df_indexed.loc[target_ids].reset_index(drop=True)


def load_text_split(
    split_name: SplitName,
    split_mode: SplitMode = "inter",
    dataset_config: DatasetConfig | None = None,
) -> tuple[
    list[str],
    list[list[str]],
    list[list[list[int]]],
    list[list[str]],
    list[list[int]],
]:
    """Load clean Python lists for HMM and text-only Transformer (BERT) pipelines.

    Returns:
        Tuple of `(sample_ids, tokens, bboxes, bio_tags, label_ids)`.
    """
    df = _load_split_dataframe(
        split_name=split_name,
        split_mode=split_mode,
        dataset_config=dataset_config,
    )
    sample_ids = [str(s) for s in df["sample_id"].tolist()]
    tokens = [[str(t) for t in row] for row in df["tokens"].tolist()]
    bboxes = [[[int(c) for c in box] for box in row] for row in df["bboxes"].tolist()]
    bio_tags = [[str(tag) for tag in row] for row in df["bio_tags"].tolist()]
    label_ids = [[int(lid) for lid in row] for row in df["label_ids"].tolist()]
    return sample_ids, tokens, bboxes, bio_tags, label_ids


class InvoiceSequenceDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning word IDs, character IDs, and BIO label IDs per invoice."""

    def __init__(
        self,
        tokens_list: Sequence[Sequence[str]],
        label_ids_list: Sequence[Sequence[int]],
        vocab: Vocabulary,
        sample_ids: Sequence[str] | None = None,
        max_seq_len: int | None = None,
        max_word_len: int = 32,
    ) -> None:
        if len(tokens_list) != len(label_ids_list):
            raise ValueError("tokens_list and label_ids_list must have equal length.")
        if sample_ids is not None and len(sample_ids) != len(tokens_list):
            raise ValueError("sample_ids length must match tokens_list.")

        self.tokens_list = [
            [str(t) for t in (seq[:max_seq_len] if max_seq_len else seq)]
            for seq in tokens_list
        ]
        self.label_ids_list = [
            [int(y) for y in (seq[:max_seq_len] if max_seq_len else seq)]
            for seq in label_ids_list
        ]
        self.vocab = vocab
        self.sample_ids = (
            [str(s) for s in sample_ids]
            if sample_ids is not None
            else [str(i) for i in range(len(self.tokens_list))]
        )
        self.max_word_len = max_word_len

    @classmethod
    def from_split(
        cls,
        split_name: SplitName,
        vocab: Vocabulary,
        split_mode: SplitMode = "inter",
        dataset_config: DatasetConfig | None = None,
        max_seq_len: int | None = None,
        max_word_len: int = 32,
    ) -> InvoiceSequenceDataset:
        """Instantiate dataset directly from a processed split."""
        sample_ids, tokens, _, _, label_ids = load_text_split(
            split_name=split_name,
            split_mode=split_mode,
            dataset_config=dataset_config,
        )
        return cls(
            tokens_list=tokens,
            label_ids_list=label_ids,
            vocab=vocab,
            sample_ids=sample_ids,
            max_seq_len=max_seq_len,
            max_word_len=max_word_len,
        )

    def __len__(self) -> int:
        return len(self.tokens_list)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        tokens = self.tokens_list[idx]
        labels = self.label_ids_list[idx]
        word_ids = self.vocab.encode_words(tokens)
        char_ids = self.vocab.encode_chars(tokens, max_word_len=self.max_word_len)
        return {
            "sample_id": self.sample_ids[idx],
            "word_ids": word_ids,
            "char_ids": char_ids,
            "label_ids": labels,
            "length": len(tokens),
            "tokens": tokens,
        }


def collate_sequence_batch(
    batch: Sequence[dict[str, Any]],
    pad_word_id: int = Vocabulary.PAD_ID,
    pad_char_id: int = Vocabulary.PAD_ID,
    pad_label_id: int = 0,
) -> dict[str, Any]:
    """Pad a batch of variable-length InvoiceSequenceDataset items into dense tensors.

    `pad_label_id` defaults to `0` (`O`) so CRF layers (which reject negative tag indices)
    can consume `label_ids` directly alongside `attention_mask`.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    batch_size = len(batch)
    max_seq_len = max(int(item["length"]) for item in batch)
    max_word_len = max(
        (len(chars) for item in batch for chars in item["char_ids"]),
        default=1,
    )
    max_word_len = max(1, max_word_len)

    word_ids = torch.full((batch_size, max_seq_len), pad_word_id, dtype=torch.long)
    char_ids = torch.full(
        (batch_size, max_seq_len, max_word_len),
        pad_char_id,
        dtype=torch.long,
    )
    label_ids = torch.full((batch_size, max_seq_len), pad_label_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)
    lengths = torch.zeros((batch_size,), dtype=torch.long)

    raw_tokens: list[list[str]] = []
    sample_ids: list[str] = []

    for b_idx, item in enumerate(batch):
        seq_len = int(item["length"])
        lengths[b_idx] = seq_len
        if seq_len > 0:
            word_ids[b_idx, :seq_len] = torch.tensor(item["word_ids"], dtype=torch.long)
            label_ids[b_idx, :seq_len] = torch.tensor(item["label_ids"], dtype=torch.long)
            attention_mask[b_idx, :seq_len] = True
            for t_idx, ch_list in enumerate(item["char_ids"]):
                w_len = len(ch_list)
                char_ids[b_idx, t_idx, :w_len] = torch.tensor(ch_list, dtype=torch.long)

        raw_tokens.append(list(item["tokens"]))
        sample_ids.append(str(item["sample_id"]))

    return {
        "sample_ids": sample_ids,
        "word_ids": word_ids,
        "char_ids": char_ids,
        "label_ids": label_ids,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "tokens": raw_tokens,
    }


class LayoutLMv3RawDataset(Dataset[dict[str, Any]]):
    """Dataset joining processed Parquet tokens/bboxes/labels with HF PIL Images."""

    def __init__(
        self,
        split_name: SplitName = "train",
        split_mode: SplitMode = "inter",
        dataset_config: DatasetConfig | None = None,
        hf_dataset: Any | None = None,
        verify_id: bool = True,
    ) -> None:
        self.cfg = dataset_config or load_dataset_config()
        self.df = _load_split_dataframe(
            split_name=split_name,
            split_mode=split_mode,
            dataset_config=self.cfg,
        )
        self.hf_dataset = hf_dataset if hf_dataset is not None else load_fatura2_dataset(self.cfg)
        self.verify_id = verify_id

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        hf_split = str(row["hf_split"])
        row_idx_col = "hf_row_idx" if "hf_row_idx" in row.index else "hf_index"
        hf_row_idx = int(row[row_idx_col])
        expected_hf_id = str(row["hf_id"])

        hf_record = self.hf_dataset[hf_split][hf_row_idx]
        actual_hf_id = str(hf_record["id"])
        if self.verify_id and actual_hf_id != expected_hf_id:
            raise ValueError(
                f"HF record ID mismatch at ({hf_split}, {hf_row_idx}): "
                f"expected {expected_hf_id!r}, got {actual_hf_id!r}"
            )

        image = hf_record["image"]
        if hasattr(image, "convert"):
            image = image.convert("RGB")

        return {
            "sample_id": str(row["sample_id"]),
            "hf_split": hf_split,
            "hf_row_idx": hf_row_idx,
            "hf_id": expected_hf_id,
            "image": image,
            "tokens": [str(t) for t in row["tokens"]],
            "bboxes": [[int(c) for c in box] for box in row["bboxes"]],
            "bio_tags": [str(tag) for tag in row["bio_tags"]],
            "label_ids": [int(lid) for lid in row["label_ids"]],
        }


def compute_class_weights(
    train_parquet_path: str | Path = "data/processed/train.parquet",
    num_labels: int = 21,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Compute capped inverse-frequency class weights strictly from the training split.

    Labels with zero training support receive a safe neutral weight of `1.0` to
    avoid division by zero (`inf`/`nan`).
    """
    if num_labels < 1:
        raise ValueError(f"num_labels must be >= 1, got {num_labels}")
    if max_weight <= 0:
        raise ValueError(f"max_weight must be > 0, got {max_weight}")

    resolved = resolve_path(train_parquet_path)
    df = pd.read_parquet(resolved, columns=["label_ids"])

    counts: Counter[int] = Counter()
    total_tokens = 0
    for seq in df["label_ids"]:
        for lid in seq:
            idx = int(lid)
            if idx < 0 or idx >= num_labels:
                raise ValueError(f"Label ID {idx} out of range [0, {num_labels - 1}]")
            counts[idx] += 1
            total_tokens += 1

    if total_tokens == 0:
        return torch.ones(num_labels, dtype=torch.float32)

    present_classes = sum(1 for c in range(num_labels) if counts[c] > 0)
    weights = torch.ones(num_labels, dtype=torch.float32)
    for c in range(num_labels):
        cnt = counts[c]
        if cnt > 0:
            raw_w = float(total_tokens) / float(present_classes * cnt)
            weights[c] = min(max(raw_w, 1e-4), float(max_weight))
        else:
            weights[c] = 1.0

    return weights
