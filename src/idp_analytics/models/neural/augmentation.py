"""Span-preserving BIO chunk permutation augmentation for training sequences."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.utils.data import Dataset


def _extract_bio_chunks(
    label_ids: Sequence[int],
    id2label: Mapping[int, str],
) -> list[tuple[int, int]]:
    """Partition token indices into atomic entity-span chunks and contiguous O-runs."""
    n = len(label_ids)
    chunks: list[tuple[int, int]] = []
    i = 0
    while i < n:
        tag = id2label[int(label_ids[i])]
        if tag == "O":
            j = i + 1
            while j < n and id2label[int(label_ids[j])] == "O":
                j += 1
            chunks.append((i, j))
            i = j
        elif tag.startswith("B-"):
            entity = tag[2:]
            j = i + 1
            while j < n and id2label[int(label_ids[j])] == f"I-{entity}":
                j += 1
            chunks.append((i, j))
            i = j
        else:
            # Handle any stray I-X run atomically as a single chunk
            entity = tag[2:] if tag.startswith("I-") else tag
            j = i + 1
            while j < n and id2label[int(label_ids[j])] == f"I-{entity}":
                j += 1
            chunks.append((i, j))
            i = j
    return chunks


def permute_bio_chunks(
    word_ids: Sequence[int],
    char_ids: Sequence[Sequence[int]],
    label_ids: Sequence[int],
    tokens: Sequence[str],
    id2label: Mapping[int | str, str],
    rng: random.Random,
) -> tuple[list[int], list[list[int]], list[int], list[str]]:
    """Randomly permute atomic BIO entity spans and O-runs while keeping every span intact."""
    n = len(tokens)
    if not (len(word_ids) == len(char_ids) == len(label_ids) == n):
        raise ValueError("word_ids, char_ids, label_ids, and tokens must have identical lengths.")
    if n == 0:
        return [], [], [], []

    norm_id2label = {int(k): str(v) for k, v in id2label.items()}
    chunks = _extract_bio_chunks(label_ids, norm_id2label)
    if len(chunks) <= 1:
        return (
            list(word_ids),
            [list(c) for c in char_ids],
            list(label_ids),
            list(tokens),
        )

    shuffled_chunks = list(chunks)
    rng.shuffle(shuffled_chunks)

    out_words: list[int] = []
    out_chars: list[list[int]] = []
    out_labels: list[int] = []
    out_tokens: list[str] = []

    for start, end in shuffled_chunks:
        out_words.extend(word_ids[start:end])
        out_chars.extend(list(c) for c in char_ids[start:end])
        out_labels.extend(label_ids[start:end])
        out_tokens.extend(tokens[start:end])

    return out_words, out_chars, out_labels, out_tokens


class SpanShuffleDataset(Dataset[dict[str, Any]]):
    """Training-only wrapper that randomly permutes atomic BIO chunks on the fly."""

    def __init__(
        self,
        base_dataset: Dataset[dict[str, Any]],
        id2label: Mapping[int | str, str],
        shuffle_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= shuffle_prob <= 1.0:
            raise ValueError(f"shuffle_prob must be in [0.0, 1.0], got {shuffle_prob}")
        self.base_dataset = base_dataset
        self.id2label = {int(k): str(v) for k, v in id2label.items()}
        self.shuffle_prob = float(shuffle_prob)
        self.seed = int(seed)
        self._rng: random.Random | None = None
        self._rng_worker_id: int | None = None

    def _get_rng(self) -> random.Random:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else -1
        if self._rng is None or self._rng_worker_id != worker_id:
            offset = 0 if worker_id < 0 else (worker_id + 1) * 100_003
            self._rng = random.Random(self.seed + offset)
            self._rng_worker_id = worker_id
        return self._rng

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base_dataset[idx])
        if self.shuffle_prob <= 0.0:
            return item

        rng = self._get_rng()
        if rng.random() < self.shuffle_prob:
            w, c, y, t = permute_bio_chunks(
                word_ids=item["word_ids"],
                char_ids=item["char_ids"],
                label_ids=item["label_ids"],
                tokens=item["tokens"],
                id2label=self.id2label,
                rng=rng,
            )
            item["word_ids"] = w
            item["char_ids"] = c
            item["label_ids"] = y
            item["tokens"] = t
            item["length"] = len(t)
        return item
