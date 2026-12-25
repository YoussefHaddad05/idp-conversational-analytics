"""LayoutLMv3 multimodal sequence tagger for receipt/invoice BIO extraction."""

from __future__ import annotations

import json
import logging
import math
import random
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3ImageProcessor,
    LayoutLMv3Model,
    LayoutLMv3Processor,
    LayoutLMv3TokenizerFast,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from idp_analytics.config import load_dataset_config, resolve_path
from idp_analytics.data.bio_converter import load_labels_json
from idp_analytics.evaluation.metrics import evaluate_bio_predictions, save_metrics_report
from idp_analytics.models.base import BaseSequenceTagger, count_parameters
from idp_analytics.models.neural.trainer import (
    ModelEMA,
    move_batch_to_device,
    resolve_device,
    set_seed,
)

logger = logging.getLogger(__name__)

_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
_O_CONTEXT_PREFIX = "O>"
_SPATIAL_DIM = 7


def resolve_image_path(image_path: str | Path, raw_dir: str | Path | None = None) -> Path:
    """Resolve an image path across local Windows, repo-relative, and Kaggle layouts."""
    raw_str = str(image_path).replace("\\", "/").strip()
    if not raw_str:
        raise FileNotFoundError("Empty image_path provided.")

    candidates: list[Path] = []
    direct = Path(raw_str)
    candidates.append(direct)
    if raw_dir is not None:
        candidates.append(Path(raw_dir) / raw_str)
    candidates.append(resolve_path(raw_str))
    try:
        ds_raw_dir = resolve_path(load_dataset_config().dataset.raw_dir)
        candidates.append(ds_raw_dir / raw_str)
    except Exception:
        pass

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Unable to locate image file for {image_path!r} (tried {candidates})")


def load_rgb_image(image_path: str | Path, raw_dir: str | Path | None = None) -> Image.Image:
    """Load an image file and guarantee 3-channel RGB mode (handling LA/L/RGBA receipts)."""
    resolved = resolve_image_path(image_path, raw_dir=raw_dir)
    with Image.open(resolved) as im:
        return im.convert("RGB")


def clamp_bbox(box: Sequence[int | float] | None) -> list[int]:
    """Clamp `[x0, y0, x1, y1]` strictly to integer `[0, 1000]` with `x0 <= x1`, `y0 <= y1`."""
    if box is None or len(box) != 4:
        return [0, 0, 0, 0]

    coords: list[int] = []
    for val in box:
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return [0, 0, 0, 0]
        if not math.isfinite(fval):
            return [0, 0, 0, 0]
        coords.append(max(0, min(1000, int(round(fval)))))

    x0, y0, x1, y1 = coords
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def clamp_bboxes(
    bboxes: Sequence[Sequence[int | float]] | None,
    num_tokens: int,
) -> list[list[int]]:
    """Sanitize and align a document's bbox list to exact `num_tokens` length."""
    if num_tokens <= 0:
        return []
    if bboxes is None:
        return [[0, 0, 0, 0] for _ in range(num_tokens)]

    cleaned = [clamp_bbox(box) for box in list(bboxes)[:num_tokens]]
    while len(cleaned) < num_tokens:
        cleaned.append([0, 0, 0, 0])
    return cleaned


def compute_line_y_ranks(bboxes: Sequence[Sequence[int]]) -> list[float]:
    """Compute normalized `[0, 1]` vertical position ranks across a document's boxes."""
    if not bboxes:
        return []
    y_centers = [0.5 * (int(b[1]) + int(b[3])) for b in bboxes]
    sorted_unique = sorted(set(y_centers))
    denom = float(max(1, len(sorted_unique) - 1))
    rank_lookup = {yc: float(idx) / denom for idx, yc in enumerate(sorted_unique)}
    return [rank_lookup[yc] for yc in y_centers]


def build_o_context_label_maps(
    base_id2label: Mapping[int | str, str],
    base_label2id: Mapping[str, int],
) -> tuple[dict[str, str], dict[str, int], list[int]]:
    """Expand 25 BIO labels into 37 (`25` BIO + `12` `O><ENTITY>` boundary states)."""
    sorted_ids = sorted(int(k) for k in base_id2label)
    aug_id2label: dict[str, str] = {str(k): str(base_id2label[str(k)] if str(k) in base_id2label else base_id2label[k]) for k in sorted_ids}
    aug_label2id: dict[str, int] = {str(k): int(v) for k, v in base_label2id.items()}

    entities: list[str] = []
    for idx in sorted_ids:
        lbl = aug_id2label[str(idx)]
        if lbl.startswith("B-"):
            ent = lbl[2:]
            if ent not in entities:
                entities.append(ent)

    o_aux_ids: list[int] = []
    next_id = max(sorted_ids, default=-1) + 1
    for ent in entities:
        aux_lbl = f"{_O_CONTEXT_PREFIX}{ent}"
        if aux_lbl not in aug_label2id:
            aug_id2label[str(next_id)] = aux_lbl
            aug_label2id[aux_lbl] = next_id
            o_aux_ids.append(next_id)
            next_id += 1
        else:
            o_aux_ids.append(aug_label2id[aux_lbl])
    return aug_id2label, aug_label2id, o_aux_ids


def apply_o_context_split(
    word_tags: Sequence[str],
    aug_label2id: Mapping[str, int],
) -> list[int]:
    """Relabel training `O` words immediately preceding `B-<ENT>` into `O><ENT>`."""
    out: list[int] = []
    o_id = int(aug_label2id["O"])
    n_words = len(word_tags)
    for idx, raw_tag in enumerate(word_tags):
        tag = str(raw_tag)
        if tag == "O" and idx + 1 < n_words:
            next_tag = str(word_tags[idx + 1])
            if next_tag.startswith("B-"):
                aux_tag = f"{_O_CONTEXT_PREFIX}{next_tag[2:]}"
                out.append(int(aug_label2id.get(aux_tag, o_id)))
                continue
        out.append(int(aug_label2id.get(tag, o_id)))
    return out


def marginalize_o_context_probs(
    logits: torch.Tensor,
    *,
    o_base_id: int,
    o_aux_ids: Sequence[int],
    num_base_labels: int,
) -> torch.Tensor:
    """Marginalize `O` + `O>*` probabilities into the single `O` probability slot."""
    probs = F.softmax(logits.float(), dim=-1)
    base_probs = probs[..., :num_base_labels].clone()
    if o_aux_ids:
        aux_idx = torch.tensor(list(o_aux_ids), dtype=torch.long, device=probs.device)
        base_probs[..., o_base_id] = base_probs[..., o_base_id] + probs.index_select(
            -1, aux_idx
        ).sum(dim=-1)
    return base_probs


def align_word_labels_to_subwords(
    word_ids: Sequence[int | None],
    word_label_ids: Sequence[int],
    *,
    seen_words: set[int] | None = None,
    chunk_idx: int = 0,
    ignore_index: int = -100,
) -> list[int]:
    """Assign word-level label IDs to first subwords and `ignore_index` elsewhere."""
    valid_positions = [idx for idx, wid in enumerate(word_ids) if wid is not None]
    first_valid_pos = valid_positions[0] if valid_positions else -1
    split_tail_wid = (
        word_ids[first_valid_pos]
        if (
            chunk_idx > 0
            and first_valid_pos >= 0
            and seen_words is not None
            and word_ids[first_valid_pos] in seen_words
        )
        else None
    )

    aligned: list[int] = []
    prev_wid: int | None = None
    for wid in word_ids:
        if wid is None or wid == split_tail_wid:
            aligned.append(ignore_index)
        elif wid != prev_wid:
            aligned.append(int(word_label_ids[wid]))
        else:
            aligned.append(ignore_index)
        prev_wid = wid
    return aligned


def repair_iob2_sequence(tags: Sequence[str]) -> list[str]:
    """Repair illegal IOB2 transitions (e.g. `O -> I-X` or `B-X -> I-Y`) to valid `B-*`."""
    repaired: list[str] = []
    prev_entity: str | None = None
    for raw_tag in tags:
        tag = str(raw_tag)
        if tag == "O" or "-" not in tag:
            repaired.append("O")
            prev_entity = None
            continue

        prefix, entity = tag.split("-", 1)
        if prefix == "I" and prev_entity != entity:
            repaired.append(f"B-{entity}")
        elif prefix in {"B", "I"}:
            repaired.append(f"{prefix}-{entity}")
        else:
            repaired.append(f"B-{entity}")
        prev_entity = entity
    return repaired


def _stack_pixel_values(pixel_values: Any, expected_chunks: int) -> torch.Tensor:
    """Convert HuggingFace `pixel_values` (list or Tensor) into `(N, 3, H, W)` Tensor."""
    if isinstance(pixel_values, torch.Tensor):
        pv = pixel_values
        if pv.ndim == 3:
            pv = pv.unsqueeze(0)
    else:
        tensors = [torch.as_tensor(item) for item in pixel_values]
        pv = torch.stack(tensors, dim=0)

    if pv.shape[0] == 1 and expected_chunks > 1:
        pv = pv.repeat(expected_chunks, 1, 1, 1)
    elif pv.shape[0] != expected_chunks:
        raise ValueError(
            f"Chunk count mismatch: expected {expected_chunks} pixel_values, got {pv.shape[0]}"
        )
    return pv


def _extract_chunk_word_ids(encoding: Any, chunk_idx: int) -> list[int | None]:
    if hasattr(encoding, "word_ids") and callable(encoding.word_ids):
        return list(encoding.word_ids(batch_index=chunk_idx))
    if isinstance(encoding, Mapping) and "word_ids_list" in encoding:
        return list(encoding["word_ids_list"][chunk_idx])
    raise AttributeError("Processor encoding must expose `.word_ids(batch_index=...)`.")


def _encode_document_chunks(
    processor: Any,
    *,
    image: Image.Image,
    tokens: Sequence[str],
    bboxes: Sequence[Sequence[int]],
    max_length: int,
    stride: int,
    label_ids: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Tokenize/chunk a single document into <=`max_length` sliding-window features."""
    toks = [str(t) for t in tokens]
    safe_boxes = clamp_bboxes(bboxes, len(toks))
    line_y_ranks = compute_line_y_ranks(safe_boxes)

    enc = processor(
        image,
        toks,
        boxes=safe_boxes,
        max_length=max_length,
        stride=stride,
        truncation=True,
        padding="max_length",
        return_overflowing_tokens=True,
        return_tensors="pt",
    )

    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    bbox_tensor = enc["bbox"]
    n_chunks = int(input_ids.shape[0])
    pixel_values = _stack_pixel_values(enc["pixel_values"], expected_chunks=n_chunks)

    chunks: list[dict[str, Any]] = []
    seen_words: set[int] = set()
    for chunk_idx in range(n_chunks):
        word_ids = _extract_chunk_word_ids(enc, chunk_idx)
        valid_positions = [pos for pos, wid in enumerate(word_ids) if wid is not None]
        first_valid = valid_positions[0] if valid_positions else -1
        last_valid = valid_positions[-1] if valid_positions else -1
        split_tail_wid = (
            word_ids[first_valid]
            if (chunk_idx > 0 and first_valid >= 0 and word_ids[first_valid] in seen_words)
            else None
        )

        wid_to_local: dict[int, int] = {}
        active_wids: list[int] = []
        first_subword_pos: list[int] = []
        word_margins: list[int] = []
        subword_word_idx: list[int] = []

        for pos, wid in enumerate(word_ids):
            if wid is None or wid == split_tail_wid:
                subword_word_idx.append(-1)
                continue
            if wid not in wid_to_local:
                local_idx = len(active_wids)
                wid_to_local[wid] = local_idx
                active_wids.append(wid)
                first_subword_pos.append(pos)
                word_margins.append(min(pos - first_valid, last_valid - pos))
            subword_word_idx.append(wid_to_local[wid])

        word_geom_rows: list[list[float]] = []
        for wid in active_wids:
            x0, y0, x1, y1 = safe_boxes[wid]
            word_geom_rows.append(
                [
                    x0 / 1000.0,
                    y0 / 1000.0,
                    x1 / 1000.0,
                    y1 / 1000.0,
                    (x1 - x0) / 1000.0,
                    (y1 - y0) / 1000.0,
                    line_y_ranks[wid],
                ]
            )

        word_geom = (
            torch.tensor(word_geom_rows, dtype=torch.float32)
            if word_geom_rows
            else torch.zeros((0, _SPATIAL_DIM), dtype=torch.float32)
        )

        item: dict[str, Any] = {
            "chunk_idx": chunk_idx,
            "input_ids": input_ids[chunk_idx],
            "attention_mask": attention_mask[chunk_idx],
            "bbox": bbox_tensor[chunk_idx],
            "pixel_values": pixel_values[chunk_idx],
            "word_ids": word_ids,
            "subword_word_idx": torch.tensor(subword_word_idx, dtype=torch.long),
            "first_subword_pos": torch.tensor(first_subword_pos, dtype=torch.long),
            "word_geom": word_geom,
            "word_mask": torch.ones((len(active_wids),), dtype=torch.bool),
            "active_wids": active_wids,
            "word_margins": word_margins,
        }
        if label_ids is not None:
            aligned = align_word_labels_to_subwords(
                word_ids,
                label_ids,
                seen_words=seen_words,
                chunk_idx=chunk_idx,
            )
            item["labels"] = torch.tensor(aligned, dtype=torch.long)
            item["word_labels"] = torch.tensor(
                [int(label_ids[wid]) for wid in active_wids],
                dtype=torch.long,
            )

        seen_words.update(wid for wid in word_ids if wid is not None)
        chunks.append(item)
    return chunks


def apply_bbox_jitter_to_chunk(
    item: Mapping[str, Any],
    bbox_jitter: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Apply per-word bounded random 2D coordinate jitter `[0, 1000]` in memory."""
    if bbox_jitter <= 0:
        return dict(item)

    out = dict(item)
    bbox = item["bbox"].clone()
    subword_word_idx = item["subword_word_idx"]
    word_geom = item["word_geom"].clone() if "word_geom" in item else None
    n_words = int(word_geom.shape[0]) if word_geom is not None else int(subword_word_idx.max().item() + 1)

    for m in range(n_words):
        pos_mask = subword_word_idx == m
        if not bool(pos_mask.any().item()):
            continue
        x0, y0, x1, y1 = (int(v) for v in bbox[pos_mask][0].tolist())
        nx0 = max(0, min(1000, x0 + rng.randint(-bbox_jitter, bbox_jitter)))
        ny0 = max(0, min(1000, y0 + rng.randint(-bbox_jitter, bbox_jitter)))
        nx1 = max(0, min(1000, x1 + rng.randint(-bbox_jitter, bbox_jitter)))
        ny1 = max(0, min(1000, y1 + rng.randint(-bbox_jitter, bbox_jitter)))
        if nx0 > nx1:
            nx0, nx1 = nx1, nx0
        if ny0 > ny1:
            ny0, ny1 = ny1, ny0
        bbox[pos_mask] = torch.tensor([nx0, ny0, nx1, ny1], dtype=bbox.dtype)
        if word_geom is not None:
            word_geom[m, 0] = nx0 / 1000.0
            word_geom[m, 1] = ny0 / 1000.0
            word_geom[m, 2] = nx1 / 1000.0
            word_geom[m, 3] = ny1 / 1000.0
            word_geom[m, 4] = (nx1 - nx0) / 1000.0
            word_geom[m, 5] = (ny1 - ny0) / 1000.0

    out["bbox"] = bbox
    if word_geom is not None:
        out["word_geom"] = word_geom
    return out


class LayoutLMv3WordPoolingModel(nn.Module):
    """LayoutLMv3Model + Last-4-Layer Mix + Word Pooling + 2D Spatial Skip + MSD Head."""

    def __init__(
        self,
        backbone: LayoutLMv3Model,
        num_labels: int,
        *,
        num_msd: int = 5,
        head_dropout: float = 0.2,
        spatial_dim: int = _SPATIAL_DIM,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_labels = int(num_labels)
        self.num_msd = max(1, int(num_msd))
        self.head_dropout = float(head_dropout)
        self.spatial_dim = int(spatial_dim)

        hidden_size = int(backbone.config.hidden_size)
        self.hidden_size = hidden_size
        self.layer_weights = nn.Parameter(torch.zeros(4))
        proj_in = hidden_size * 2 + self.spatial_dim
        self.word_proj = nn.Sequential(
            nn.LayerNorm(proj_in),
            nn.Linear(proj_in, hidden_size),
            nn.GELU(),
        )
        self.dropouts = nn.ModuleList(
            [nn.Dropout(self.head_dropout) for _ in range(self.num_msd)]
        )
        self.classifier = nn.Linear(hidden_size, self.num_labels)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bbox: torch.Tensor,
        pixel_values: torch.Tensor,
        subword_word_idx: torch.Tensor,
        first_subword_pos: torch.Tensor,
        word_geom: torch.Tensor,
    ) -> torch.Tensor:
        """Compute word-level logits `(B, W, num_labels)` from chunk inputs."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bbox=bbox,
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        # LayoutLMv3Model appends visual patch tokens after text tokens; slice strictly to text_len
        text_len = int(input_ids.shape[1])
        last_four = torch.stack(
            [h[:, :text_len, :] for h in outputs.hidden_states[-4:]],
            dim=0,
        )  # (4, B, L_text, H)
        layer_mix = F.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        seq_hidden = (last_four * layer_mix.to(last_four.dtype)).sum(dim=0)  # (B, L_text, H)

        bsz, _, h_dim = seq_hidden.shape
        n_words = int(first_subword_pos.shape[1])

        gather_idx = first_subword_pos.clamp(min=0).unsqueeze(-1).expand(-1, -1, h_dim)
        h_first = torch.gather(seq_hidden, dim=1, index=gather_idx)  # (B, W, H)

        valid_sub = subword_word_idx >= 0  # (B, L)
        safe_widx = subword_word_idx.clamp(min=0)  # (B, L)
        word_sum = seq_hidden.new_zeros((bsz, n_words, h_dim))
        if n_words > 0:
            masked_hidden = seq_hidden * valid_sub.unsqueeze(-1).to(seq_hidden.dtype)
            word_sum.scatter_add_(1, safe_widx.unsqueeze(-1).expand(-1, -1, h_dim), masked_hidden)
            word_cnt = seq_hidden.new_zeros((bsz, n_words, 1))
            word_cnt.scatter_add_(
                1,
                safe_widx.unsqueeze(-1),
                valid_sub.unsqueeze(-1).to(seq_hidden.dtype),
            )
            h_mean = word_sum / word_cnt.clamp(min=1.0)
        else:
            h_mean = word_sum

        combined = torch.cat(
            [h_first, h_mean, word_geom.to(seq_hidden.dtype)],
            dim=-1,
        )  # (B, W, 2H + 7)
        projected = self.word_proj(combined)

        if self.training and len(self.dropouts) > 1:
            logits_sum = self.classifier(self.dropouts[0](projected))
            for drop in self.dropouts[1:]:
                logits_sum = logits_sum + self.classifier(drop(projected))
            return logits_sum / float(len(self.dropouts))

        return self.classifier(self.dropouts[0](projected))


class _LayoutLMv3ChunkDataset(Dataset[dict[str, Any]]):
    """Dataset yielding chunked tensor features for LayoutLMv3 fine-tuning."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        processor: Any,
        *,
        max_length: int = 512,
        stride: int = 128,
        raw_dir: str | Path | None = None,
        cache_features: bool = True,
        bbox_jitter: int = 0,
        seed: int = 42,
        override_label_ids: Sequence[Sequence[int]] | None = None,
    ) -> None:
        self.records = list(records)
        self.processor = processor
        self.max_length = max_length
        self.stride = stride
        self.raw_dir = raw_dir
        self.cache_features = cache_features
        self.bbox_jitter = int(bbox_jitter)
        self._rng = random.Random(seed)
        self.samples: list[dict[str, Any]] = []

        for doc_idx, rec in enumerate(self.records):
            image = (
                rec["image"].convert("RGB")
                if rec.get("image") is not None
                else load_rgb_image(rec["image_path"], raw_dir=raw_dir)
            )
            word_labels = (
                override_label_ids[doc_idx]
                if override_label_ids is not None
                else rec["label_ids"]
            )
            chunks = _encode_document_chunks(
                processor,
                image=image,
                tokens=rec["tokens"],
                bboxes=rec["bboxes"],
                max_length=max_length,
                stride=stride,
                label_ids=word_labels,
            )
            for ch in chunks:
                entry: dict[str, Any] = {
                    "input_ids": ch["input_ids"],
                    "attention_mask": ch["attention_mask"],
                    "bbox": ch["bbox"],
                    "labels": ch["labels"],
                    "subword_word_idx": ch["subword_word_idx"],
                    "first_subword_pos": ch["first_subword_pos"],
                    "word_geom": ch["word_geom"],
                    "word_mask": ch["word_mask"],
                    "word_labels": ch["word_labels"],
                }
                if self.cache_features:
                    entry["pixel_values"] = ch["pixel_values"]
                else:
                    entry["doc_idx"] = doc_idx
                    entry["chunk_idx"] = ch["chunk_idx"]
                self.samples.append(entry)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.samples[idx]
        if self.cache_features:
            item = entry
        else:
            rec = self.records[int(entry["doc_idx"])]
            image = (
                rec["image"].convert("RGB")
                if rec.get("image") is not None
                else load_rgb_image(rec["image_path"], raw_dir=self.raw_dir)
            )
            pv = _stack_pixel_values(
                self.processor.image_processor(image, return_tensors="pt")["pixel_values"],
                expected_chunks=1,
            )[0]
            item = {**entry, "pixel_values": pv}

        if self.bbox_jitter > 0:
            item = apply_bbox_jitter_to_chunk(item, self.bbox_jitter, self._rng)
        return item


def _collate_chunks(
    batch: Sequence[Mapping[str, Any]],
    *,
    use_word_pooling: bool = False,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        k: torch.stack([item[k] for item in batch], dim=0)
        for k in ("input_ids", "attention_mask", "bbox", "pixel_values")
    }
    if not use_word_pooling:
        if "labels" in batch[0]:
            out["labels"] = torch.stack([item["labels"] for item in batch], dim=0)
        return out

    bsz = len(batch)
    max_words = max(int(item["first_subword_pos"].shape[0]) for item in batch)
    first_subword_pos = torch.zeros((bsz, max_words), dtype=torch.long)
    word_geom = torch.zeros((bsz, max_words, _SPATIAL_DIM), dtype=torch.float32)
    word_mask = torch.zeros((bsz, max_words), dtype=torch.bool)
    has_word_labels = "word_labels" in batch[0]
    word_labels = torch.full((bsz, max_words), -100, dtype=torch.long) if has_word_labels else None

    for b_idx, item in enumerate(batch):
        n_w = int(item["first_subword_pos"].shape[0])
        if n_w > 0:
            first_subword_pos[b_idx, :n_w] = item["first_subword_pos"]
            word_geom[b_idx, :n_w] = item["word_geom"]
            word_mask[b_idx, :n_w] = item["word_mask"]
            if word_labels is not None:
                word_labels[b_idx, :n_w] = item["word_labels"]

    out["subword_word_idx"] = torch.stack([item["subword_word_idx"] for item in batch], dim=0)
    out["first_subword_pos"] = first_subword_pos
    out["word_geom"] = word_geom
    out["word_mask"] = word_mask
    if word_labels is not None:
        out["word_labels"] = word_labels
    return out


def build_layoutlmv3_optimizer_param_groups(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    head_lr_multiplier: float = 1.0,
) -> list[dict[str, Any]]:
    """Split parameters into 4 buckets: backbone/head x decay/no-decay."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_weights", "word_proj.0.")
    backbone_decay: list[nn.Parameter] = []
    backbone_no_decay: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no_decay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = (
            name.startswith(("classifier.", "word_proj.", "layer_weights"))
            or ".classifier." in name
        )
        is_no_decay = any(nd in name for nd in no_decay)
        if is_head and is_no_decay:
            head_no_decay.append(param)
        elif is_head:
            head_decay.append(param)
        elif is_no_decay:
            backbone_no_decay.append(param)
        else:
            backbone_decay.append(param)

    base_lr = float(lr)
    head_lr = base_lr * float(head_lr_multiplier)
    wd = float(weight_decay)

    groups: list[dict[str, Any]] = []
    for params, group_lr, group_wd in (
        (backbone_decay, base_lr, wd),
        (backbone_no_decay, base_lr, 0.0),
        (head_decay, head_lr, wd),
        (head_no_decay, head_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": group_lr, "weight_decay": group_wd})
    return groups


def compute_layoutlmv3_class_weights(
    label_seqs: Sequence[Sequence[int]],
    *,
    num_labels: int,
    o_label_id: int = 0,
    power: float = 0.0,
    max_weight: float = 2.0,
    ignore_index: int = -100,
    o_all_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    """Compute gentle capped entity weights strictly from training token counts."""
    if num_labels < 1:
        raise ValueError(f"num_labels must be >= 1, got {num_labels}")
    if float(max_weight) < 1.0:
        raise ValueError(f"class_weight_max must be >= 1.0, got {max_weight}")

    weights = torch.ones(num_labels, dtype=torch.float32)
    if float(power) <= 0.0:
        return weights

    o_set = set(o_all_ids) if o_all_ids is not None else {o_label_id}
    counts: Counter[int] = Counter()
    for seq in label_seqs:
        for raw_id in seq:
            lid = int(raw_id)
            if lid == ignore_index or lid < 0 or lid >= num_labels:
                continue
            counts[lid] += 1

    entity_counts = [
        counts[c] for c in range(num_labels) if c not in o_set and counts[c] > 0
    ]
    if not entity_counts:
        return weights

    median_entity_count = float(statistics.median(entity_counts))
    for c in range(num_labels):
        if c in o_set or counts[c] <= 0:
            weights[c] = 1.0
        else:
            raw = (median_entity_count / float(counts[c])) ** float(power)
            weights[c] = min(max(raw, 1.0), float(max_weight))
    return weights


def _compute_checkpoint_size_mb(ckpt_dir: Path) -> float:
    weight_bytes = sum(
        p.stat().st_size
        for p in ckpt_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _WEIGHT_SUFFIXES
    )
    if weight_bytes == 0:
        weight_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
    return float(weight_bytes / (1024 * 1024))


class LayoutLMv3Tagger(BaseSequenceTagger):
    """Multimodal LayoutLMv3 sequence tagger implementing `BaseSequenceTagger`."""

    MODEL_NAME = "layoutlmv3"

    def __init__(
        self,
        pretrained_model_name: str = "microsoft/layoutlmv3-base",
        *,
        num_labels: int | None = None,
        id2label: Mapping[int | str, str] | None = None,
        label2id: Mapping[str, int] | None = None,
        max_length: int = 512,
        stride: int = 128,
        use_iob2_repair: bool = True,
        use_word_pooling: bool = False,
        use_o_context_split: bool = False,
        num_msd: int = 5,
        head_dropout: float = 0.2,
        bbox_jitter: int = 0,
        val_metric: str = "sf_macro_f1",
        head_lr_multiplier: float = 1.0,
        lr_scheduler: str = "linear",
        label_smoothing: float = 0.0,
        class_weight_power: float = 0.0,
        class_weight_max: float = 2.0,
        ema_decay: float = 0.0,
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        self.pretrained_model_name = pretrained_model_name
        self.max_length = int(max_length)
        self.stride = int(stride)
        self.use_iob2_repair = bool(use_iob2_repair)
        self.use_word_pooling = bool(use_word_pooling)
        self.use_o_context_split = bool(use_o_context_split)
        self.num_msd = max(1, int(num_msd))
        self.head_dropout = float(head_dropout)
        self.bbox_jitter = int(bbox_jitter)
        if val_metric not in {"sf_macro_f1", "composite"}:
            raise ValueError(f"Unsupported val_metric: {val_metric!r}")
        self.val_metric = str(val_metric)
        if lr_scheduler not in {"linear", "cosine"}:
            raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler!r}")
        self.head_lr_multiplier = float(head_lr_multiplier)
        self.lr_scheduler = str(lr_scheduler)
        self.label_smoothing = float(label_smoothing)
        self.class_weight_power = float(class_weight_power)
        self.class_weight_max = float(class_weight_max)
        self.ema_decay = float(ema_decay)

        if id2label is None or label2id is None:
            labels_cfg = load_labels_json()
            id2label = labels_cfg["id2label"]
            label2id = labels_cfg["label2id"]

        self.base_id2label: dict[str, str] = {str(k): str(v) for k, v in id2label.items()}
        self.base_label2id: dict[str, int] = {str(k): int(v) for k, v in label2id.items()}
        self.num_base_labels = int(
            num_labels if num_labels is not None else len(self.base_id2label)
        )

        if self.use_o_context_split:
            aug_id2label, aug_label2id, o_aux_ids = build_o_context_label_maps(
                self.base_id2label,
                self.base_label2id,
            )
            self._id2label = aug_id2label
            self._label2id = aug_label2id
            self._o_aux_ids = o_aux_ids
            self.num_labels = len(self._id2label)
        else:
            self._id2label = dict(self.base_id2label)
            self._label2id = dict(self.base_label2id)
            self._o_aux_ids = []
            self.num_labels = self.num_base_labels

        self._o_base_id = int(self.base_label2id.get("O", 0))

        if processor is not None:
            self.processor = processor
        else:
            self.processor = LayoutLMv3Processor.from_pretrained(
                pretrained_model_name,
                apply_ocr=False,
            )

        if model is not None:
            self.model: nn.Module = model
        elif self.use_word_pooling:
            backbone = LayoutLMv3Model.from_pretrained(pretrained_model_name)
            self.model = LayoutLMv3WordPoolingModel(
                backbone,
                num_labels=self.num_labels,
                num_msd=self.num_msd,
                head_dropout=self.head_dropout,
            )
        else:
            hf_id2label = {int(k): str(v) for k, v in self._id2label.items()}
            hf_label2id = {str(k): int(v) for k, v in self._label2id.items()}
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                pretrained_model_name,
                num_labels=self.num_labels,
                id2label=hf_id2label,
                label2id=hf_label2id,
                ignore_mismatched_sizes=True,
            )

    @property
    def param_count(self) -> int:
        return count_parameters(self.model, trainable_only=False)

    def _resolve_images(
        self,
        num_docs: int,
        images: Sequence[Image.Image] | None = None,
        image_paths: Sequence[str | Path] | None = None,
        raw_dir: str | Path | None = None,
    ) -> list[Image.Image]:
        if images is not None:
            if len(images) != num_docs:
                raise ValueError(f"Expected {num_docs} images, got {len(images)}")
            return [img.convert("RGB") for img in images]
        if image_paths is not None:
            if len(image_paths) != num_docs:
                raise ValueError(f"Expected {num_docs} image_paths, got {len(image_paths)}")
            return [load_rgb_image(p, raw_dir=raw_dir) for p in image_paths]
        return [Image.new("RGB", (224, 224), color="white") for _ in range(num_docs)]

    def _logits_to_base_pred_ids(self, logits: torch.Tensor) -> torch.Tensor:
        if self.use_o_context_split and logits.shape[-1] > self.num_base_labels:
            probs = marginalize_o_context_probs(
                logits,
                o_base_id=self._o_base_id,
                o_aux_ids=self._o_aux_ids,
                num_base_labels=self.num_base_labels,
            )
            return probs.argmax(dim=-1)
        return logits.argmax(dim=-1)

    def _compute_batch_logits(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(self.model, LayoutLMv3WordPoolingModel) or self.use_word_pooling:
            return self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                bbox=batch["bbox"],
                pixel_values=batch["pixel_values"],
                subword_word_idx=batch["subword_word_idx"],
                first_subword_pos=batch["first_subword_pos"],
                word_geom=batch["word_geom"],
            )
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            bbox=batch["bbox"],
            pixel_values=batch["pixel_values"],
        )
        return outputs.logits

    @torch.no_grad()
    def predict(
        self,
        tokens_list: Sequence[Sequence[str]],
        *,
        bboxes: Sequence[Sequence[Sequence[int | float]]] | None = None,
        images: Sequence[Image.Image] | None = None,
        image_paths: Sequence[str | Path] | None = None,
        raw_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        batch_size: int = 8,
    ) -> list[list[str]]:
        """Predict word-level IOB2 tag sequences with sliding-window chunk merging."""
        if len(tokens_list) == 0:
            return []

        target_device = (
            device if isinstance(device, torch.device) else resolve_device(device)
        )
        self.model.to(target_device)
        self.model.eval()

        resolved_images = self._resolve_images(
            len(tokens_list),
            images=images,
            image_paths=image_paths,
            raw_dir=raw_dir,
        )
        doc_bboxes = (
            list(bboxes)
            if bboxes is not None
            else [None] * len(tokens_list)
        )
        if len(doc_bboxes) != len(tokens_list):
            raise ValueError(
                f"Expected {len(tokens_list)} bbox lists, got {len(doc_bboxes)}"
            )

        all_chunks: list[dict[str, Any]] = []
        for doc_idx, (toks, boxes, img) in enumerate(
            zip(tokens_list, doc_bboxes, resolved_images, strict=True)
        ):
            doc_chunks = _encode_document_chunks(
                self.processor,
                image=img,
                tokens=toks,
                bboxes=clamp_bboxes(boxes, len(toks)),
                max_length=self.max_length,
                stride=self.stride,
                label_ids=None,
            )
            for ch in doc_chunks:
                ch["doc_idx"] = doc_idx
                all_chunks.append(ch)

        doc_word_scores: list[dict[int, tuple[tuple[int, int], int]]] = [
            {} for _ in range(len(tokens_list))
        ]
        use_wp = isinstance(self.model, LayoutLMv3WordPoolingModel) or self.use_word_pooling

        if use_wp:
            for start in range(0, len(all_chunks), batch_size):
                batch_chunks = all_chunks[start : start + batch_size]
                collated = _collate_chunks(batch_chunks, use_word_pooling=True)
                batch = move_batch_to_device(collated, target_device)
                logits = self._compute_batch_logits(batch)
                pred_ids = self._logits_to_base_pred_ids(logits).cpu().tolist()

                for ch, word_preds in zip(batch_chunks, pred_ids, strict=True):
                    doc_idx = int(ch["doc_idx"])
                    for m, (wid, margin) in enumerate(
                        zip(ch["active_wids"], ch["word_margins"], strict=True)
                    ):
                        score = (1, int(margin))
                        current = doc_word_scores[doc_idx].get(wid)
                        if current is None or score > current[0]:
                            doc_word_scores[doc_idx][wid] = (score, int(word_preds[m]))
        else:
            prev_chunk_words_by_doc: dict[int, set[int]] = {}
            for start in range(0, len(all_chunks), batch_size):
                batch_chunks = all_chunks[start : start + batch_size]
                collated = _collate_chunks(batch_chunks, use_word_pooling=False)
                batch = move_batch_to_device(collated, target_device)
                logits = self._compute_batch_logits(batch)
                pred_ids = self._logits_to_base_pred_ids(logits).cpu().tolist()

                for ch, seq_preds in zip(batch_chunks, pred_ids, strict=True):
                    doc_idx = int(ch["doc_idx"])
                    chunk_idx = int(ch["chunk_idx"])
                    word_ids = ch["word_ids"]
                    seen_prev = prev_chunk_words_by_doc.get(doc_idx, set())

                    valid_positions = [idx for idx, wid in enumerate(word_ids) if wid is not None]
                    if not valid_positions:
                        continue
                    first_valid = valid_positions[0]
                    last_valid = valid_positions[-1]

                    prev_wid: int | None = None
                    for pos in valid_positions:
                        wid = word_ids[pos]
                        if wid is None or wid == prev_wid:
                            prev_wid = wid
                            continue

                        is_tail = (
                            1 if (chunk_idx > 0 and pos == first_valid and wid in seen_prev) else 0
                        )
                        margin = min(pos - first_valid, last_valid - pos)
                        score = (1 - is_tail, margin)
                        current = doc_word_scores[doc_idx].get(wid)
                        if current is None or score > current[0]:
                            doc_word_scores[doc_idx][wid] = (score, int(seq_preds[pos]))
                        prev_wid = wid

                    seen_prev.update(wid for wid in word_ids if wid is not None)
                    prev_chunk_words_by_doc[doc_idx] = seen_prev

        default_o_tag = "O"
        results: list[list[str]] = []
        for doc_idx, toks in enumerate(tokens_list):
            word_map = doc_word_scores[doc_idx]
            raw_tags = [
                self.base_id2label.get(str(word_map[w][1]), default_o_tag)
                if w in word_map
                else default_o_tag
                for w in range(len(toks))
            ]
            results.append(repair_iob2_sequence(raw_tags) if self.use_iob2_repair else raw_tags)
        return results

    def _evaluate_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        split_name: str,
        split_mode: str,
        device: torch.device,
        batch_size: int = 8,
        raw_dir: str | Path | None = None,
        measure_per_doc_latency: bool = False,
        latency_sample_docs: int = 200,
        checkpoint_size_mb: float | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        tokens_list = [[str(t) for t in rec["tokens"]] for rec in records]
        bboxes_list = [rec["bboxes"] for rec in records]
        true_tags = [[str(tag) for tag in rec["bio_tags"]] for rec in records]

        images_list: list[Image.Image] | None = None
        image_paths_list: list[str] | None = None
        if all(rec.get("image") is not None for rec in records):
            images_list = [rec["image"].convert("RGB") for rec in records]
        else:
            image_paths_list = [str(rec["image_path"]) for rec in records]

        pred_tags = self.predict(
            tokens_list,
            bboxes=bboxes_list,
            images=images_list,
            image_paths=image_paths_list,
            raw_dir=raw_dir,
            device=device,
            batch_size=batch_size,
        )

        latencies_ms: list[float] | None = None
        if measure_per_doc_latency and len(records) > 0:
            latencies_ms = []
            n_probe = min(len(records), latency_sample_docs)
            for idx in range(n_probe):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                self.predict(
                    [tokens_list[idx]],
                    bboxes=[bboxes_list[idx]],
                    images=[images_list[idx]] if images_list is not None else None,
                    image_paths=[image_paths_list[idx]] if image_paths_list is not None else None,
                    raw_dir=raw_dir,
                    device=device,
                    batch_size=1,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        return evaluate_bio_predictions(
            true_tags=true_tags,
            pred_tags=pred_tags,
            model_name=self.MODEL_NAME,
            split_name=split_name,
            split_mode=split_mode,
            latencies_ms=latencies_ms,
            param_count=self.param_count,
            checkpoint_size_mb=checkpoint_size_mb,
            extra_metadata=extra_metadata,
        )

    def fit(
        self,
        train_records: Sequence[Mapping[str, Any]],
        val_records: Sequence[Mapping[str, Any]],
        test_records: Sequence[Mapping[str, Any]] | None = None,
        *,
        split_mode: str = "official",
        raw_dir: str | Path | None = None,
        batch_size: int = 4,
        grad_accum_steps: int = 4,
        eval_batch_size: int = 8,
        lr: float = 3e-5,
        head_lr_multiplier: float | None = None,
        weight_decay: float = 0.01,
        scheduler_type: str | None = None,
        lr_scheduler: str | None = None,
        warmup_ratio: float = 0.1,
        label_smoothing: float | None = None,
        class_weight_power: float | None = None,
        class_weight_max: float | None = None,
        ema_decay: float | None = None,
        bbox_jitter: int | None = None,
        val_metric: str | None = None,
        max_grad_norm: float = 1.0,
        max_epochs: int = 20,
        min_epochs: int = 3,
        patience: int = 5,
        fp16: bool = True,
        cache_features: bool = True,
        device: str = "auto",
        seed: int = 42,
        checkpoint_dir: str | Path = "checkpoints",
        metrics_dir: str | Path = "reports/metrics",
    ) -> dict[str, Any]:
        """Fine-tune LayoutLMv3 on WildReceipt records with val checkpointing."""
        set_seed(seed)
        target_device = resolve_device(device)
        self.model.to(target_device)

        eff_head_mult = (
            float(head_lr_multiplier)
            if head_lr_multiplier is not None
            else self.head_lr_multiplier
        )
        eff_scheduler = str(lr_scheduler or scheduler_type or self.lr_scheduler)
        if eff_scheduler not in {"linear", "cosine"}:
            raise ValueError(f"Unsupported lr_scheduler: {eff_scheduler!r}")
        eff_label_smoothing = (
            float(label_smoothing) if label_smoothing is not None else self.label_smoothing
        )
        eff_cw_power = (
            float(class_weight_power)
            if class_weight_power is not None
            else self.class_weight_power
        )
        eff_cw_max = (
            float(class_weight_max) if class_weight_max is not None else self.class_weight_max
        )
        eff_ema_decay = float(ema_decay) if ema_decay is not None else self.ema_decay
        eff_bbox_jitter = int(bbox_jitter) if bbox_jitter is not None else self.bbox_jitter
        eff_val_metric = str(val_metric or self.val_metric)
        if eff_val_metric not in {"sf_macro_f1", "composite"}:
            raise ValueError(f"Unsupported val_metric: {eff_val_metric!r}")

        use_wp = isinstance(self.model, LayoutLMv3WordPoolingModel) or self.use_word_pooling
        use_amp = bool(fp16 and target_device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        override_train_labels: list[list[int]] | None = None
        if self.use_o_context_split:
            override_train_labels = [
                apply_o_context_split(rec["bio_tags"], self._label2id)
                for rec in train_records
            ]

        train_ds = _LayoutLMv3ChunkDataset(
            train_records,
            self.processor,
            max_length=self.max_length,
            stride=self.stride,
            raw_dir=raw_dir,
            cache_features=cache_features,
            bbox_jitter=eff_bbox_jitter,
            seed=seed,
            override_label_ids=override_train_labels,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda batch: _collate_chunks(batch, use_word_pooling=use_wp),
        )

        class_weights_device: torch.Tensor | None = None
        if eff_cw_power > 0.0:
            lbl_key = "word_labels" if use_wp else "labels"
            train_label_seqs = [sample[lbl_key].tolist() for sample in train_ds.samples]
            cw = compute_layoutlmv3_class_weights(
                train_label_seqs,
                num_labels=self.num_labels,
                o_label_id=self._o_base_id,
                power=eff_cw_power,
                max_weight=eff_cw_max,
                o_all_ids=[self._o_base_id, *self._o_aux_ids],
            )
            class_weights_device = cw.to(target_device)

        grouped_params = build_layoutlmv3_optimizer_param_groups(
            self.model,
            lr=float(lr),
            weight_decay=float(weight_decay),
            head_lr_multiplier=eff_head_mult,
        )
        optimizer = torch.optim.AdamW(grouped_params, lr=float(lr))

        eff_accum = max(1, int(grad_accum_steps))
        steps_per_epoch = max(1, math.ceil(len(train_loader) / eff_accum))
        total_steps = max(1, steps_per_epoch * int(max_epochs))
        warmup_steps = int(total_steps * float(warmup_ratio))

        if eff_scheduler == "cosine":
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        else:
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )

        ema = (
            ModelEMA(self.model, decay=eff_ema_decay, use_warmup=True)
            if eff_ema_decay > 0.0
            else None
        )

        ckpt_dir = resolve_path(checkpoint_dir) / self.MODEL_NAME
        best_score = -1.0
        best_epoch = 0
        best_val_metrics: dict[str, Any] = {}
        epochs_no_improve = 0
        history: list[dict[str, Any]] = []
        target_key = "word_labels" if use_wp else "labels"

        for epoch in range(1, int(max_epochs) + 1):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            num_batches = 0

            for step_idx, raw_batch in enumerate(train_loader, start=1):
                batch = move_batch_to_device(raw_batch, target_device)
                is_accum_boundary = (step_idx % eff_accum == 0) or (step_idx == len(train_loader))

                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda"):
                        logits = self._compute_batch_logits(batch)
                        loss_raw = F.cross_entropy(
                            logits.float().view(-1, self.num_labels),
                            batch[target_key].view(-1),
                            weight=class_weights_device,
                            ignore_index=-100,
                            label_smoothing=eff_label_smoothing,
                        )
                        loss = loss_raw / float(eff_accum)
                    scaler.scale(loss).backward()
                    total_loss += float(loss_raw.detach().item())
                    num_batches += 1
                    if is_accum_boundary:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), float(max_grad_norm))
                        prev_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if scaler.get_scale() >= prev_scale:
                            scheduler.step()
                            if ema is not None:
                                ema.update(self.model)
                else:
                    logits = self._compute_batch_logits(batch)
                    loss_raw = F.cross_entropy(
                        logits.float().view(-1, self.num_labels),
                        batch[target_key].view(-1),
                        weight=class_weights_device,
                        ignore_index=-100,
                        label_smoothing=eff_label_smoothing,
                    )
                    loss = loss_raw / float(eff_accum)
                    loss.backward()
                    total_loss += float(loss_raw.detach().item())
                    num_batches += 1
                    if is_accum_boundary:
                        nn.utils.clip_grad_norm_(self.model.parameters(), float(max_grad_norm))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        if ema is not None:
                            ema.update(self.model)

            avg_loss = total_loss / max(1, num_batches)
            eval_ctx = ema.apply_to(self.model) if ema is not None else nullcontext()
            with eval_ctx:
                val_metrics = self._evaluate_records(
                    val_records,
                    split_name="val",
                    split_mode=split_mode,
                    device=target_device,
                    batch_size=eval_batch_size,
                    raw_dir=raw_dir,
                )
                val_micro = float(val_metrics["micro_f1"])
                val_sf_macro = float(val_metrics["support_filtered_macro_f1"])
                val_composite = 0.65 * val_micro + 0.35 * val_sf_macro
                val_score = val_composite if eff_val_metric == "composite" else val_sf_macro

                if val_score > best_score:
                    best_score = val_score
                    best_epoch = epoch
                    best_val_metrics = {
                        **val_metrics,
                        "composite_f1": round(val_composite, 6),
                    }
                    epochs_no_improve = 0
                    self.save(ckpt_dir)
                elif epoch >= int(min_epochs):
                    epochs_no_improve += 1

            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f | val_micro_f1=%.4f | "
                "val_sf_macro_f1=%.4f | val_composite=%.4f | lr=%.2e",
                epoch,
                max_epochs,
                avg_loss,
                val_micro,
                val_sf_macro,
                val_composite,
                optimizer.param_groups[0]["lr"],
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_loss, 6),
                    "val_micro_f1": val_micro,
                    "val_support_filtered_macro_f1": val_sf_macro,
                    "val_composite": round(val_composite, 6),
                }
            )

            if epoch >= int(min_epochs) and epochs_no_improve >= int(patience):
                logger.info(
                    "Early stopping triggered at epoch %d (best epoch=%d, %s=%.4f).",
                    epoch,
                    best_epoch,
                    eff_val_metric,
                    best_score,
                )
                break

        if ckpt_dir.exists():
            reload_processor = (
                None if hasattr(self.processor, "save_pretrained") else self.processor
            )
            reloaded = self.load(
                ckpt_dir,
                device=str(target_device),
                processor=reload_processor,
            )
            self.model = reloaded.model
            self.processor = reloaded.processor

        ckpt_size_mb = _compute_checkpoint_size_mb(ckpt_dir) if ckpt_dir.exists() else None
        result: dict[str, Any] = {
            "checkpoint_path": str(ckpt_dir),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "history": history,
        }

        if test_records is not None:
            test_metrics = self._evaluate_records(
                test_records,
                split_name="test",
                split_mode=split_mode,
                device=target_device,
                batch_size=eval_batch_size,
                raw_dir=raw_dir,
                measure_per_doc_latency=True,
                checkpoint_size_mb=ckpt_size_mb,
                extra_metadata={
                    "best_epoch": best_epoch,
                    "best_val_support_filtered_macro_f1": best_val_metrics.get(
                        "support_filtered_macro_f1", best_score
                    ),
                    "best_val_micro_f1": best_val_metrics.get("micro_f1"),
                    "best_val_composite": best_val_metrics.get("composite_f1"),
                    "val_metric": eff_val_metric,
                    "checkpoint_path": str(ckpt_dir),
                    "pretrained_model_name": self.pretrained_model_name,
                },
            )
            metrics_path = resolve_path(metrics_dir) / f"{self.MODEL_NAME}_{split_mode}.json"
            save_metrics_report(test_metrics, metrics_path)
            result["test_metrics"] = test_metrics
            result["metrics_path"] = str(metrics_path)
            logger.info(
                "Saved test metrics to %s (micro_f1=%.4f, sf_macro_f1=%.4f)",
                metrics_path,
                test_metrics["micro_f1"],
                test_metrics["support_filtered_macro_f1"],
            )

        return result

    def save(self, output_dir: str | Path) -> Path:
        """Persist HF backbone/model, optional `word_head.pt`, processor, and metadata."""
        ckpt_dir = resolve_path(output_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(self.model, LayoutLMv3WordPoolingModel):
            self.model.backbone.save_pretrained(ckpt_dir)
            torch.save(
                {
                    "layer_weights": self.model.layer_weights.detach().cpu(),
                    "word_proj": self.model.word_proj.state_dict(),
                    "classifier": self.model.classifier.state_dict(),
                },
                ckpt_dir / "word_head.pt",
            )
        else:
            self.model.save_pretrained(ckpt_dir)

        if hasattr(self.processor, "save_pretrained"):
            self.processor.save_pretrained(ckpt_dir)

        meta = {
            "model_name": self.MODEL_NAME,
            "pretrained_model_name": self.pretrained_model_name,
            "num_labels": self.num_labels,
            "num_base_labels": self.num_base_labels,
            "max_length": self.max_length,
            "stride": self.stride,
            "use_iob2_repair": self.use_iob2_repair,
            "use_word_pooling": isinstance(self.model, LayoutLMv3WordPoolingModel)
            or self.use_word_pooling,
            "use_o_context_split": self.use_o_context_split,
            "num_msd": self.num_msd,
            "head_dropout": self.head_dropout,
            "bbox_jitter": self.bbox_jitter,
            "val_metric": self.val_metric,
            "head_lr_multiplier": self.head_lr_multiplier,
            "lr_scheduler": self.lr_scheduler,
            "label_smoothing": self.label_smoothing,
            "class_weight_power": self.class_weight_power,
            "class_weight_max": self.class_weight_max,
            "ema_decay": self.ema_decay,
            "base_id2label": self.base_id2label,
            "base_label2id": self.base_label2id,
            "id2label": self._id2label,
            "label2id": self._label2id,
        }
        (ckpt_dir / "tagger_config.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        return ckpt_dir

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str = "auto",
        **kwargs: Any,
    ) -> LayoutLMv3Tagger:
        """Restore a saved LayoutLMv3Tagger directory (`v1`, `v2`, and `v3`)."""
        ckpt_dir = resolve_path(checkpoint_path)
        meta_path = ckpt_dir / "tagger_config.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        use_word_pooling = bool(meta.get("use_word_pooling", False))
        use_o_context_split = bool(meta.get("use_o_context_split", False))
        num_msd = int(meta.get("num_msd", 5))
        head_dropout = float(meta.get("head_dropout", 0.2))

        if use_word_pooling:
            backbone = LayoutLMv3Model.from_pretrained(ckpt_dir)
            num_labels = int(meta.get("num_labels", 25))
            model: nn.Module = LayoutLMv3WordPoolingModel(
                backbone,
                num_labels=num_labels,
                num_msd=num_msd,
                head_dropout=head_dropout,
            )
            head_path = ckpt_dir / "word_head.pt"
            head_state = torch.load(head_path, map_location="cpu", weights_only=True)
            model.layer_weights.data.copy_(head_state["layer_weights"])
            model.word_proj.load_state_dict(head_state["word_proj"])
            model.classifier.load_state_dict(head_state["classifier"])
            base_id2label = meta.get("base_id2label") or meta.get("id2label")
            base_label2id = meta.get("base_label2id") or meta.get("label2id")
            num_base_labels = int(
                meta.get("num_base_labels", len(base_id2label) if base_id2label else num_labels)
            )
        else:
            model = LayoutLMv3ForTokenClassification.from_pretrained(ckpt_dir)
            base_id2label = meta.get("base_id2label") or meta.get("id2label") or {
                str(k): str(v) for k, v in model.config.id2label.items()
            }
            base_label2id = meta.get("base_label2id") or meta.get("label2id") or {
                str(k): int(v) for k, v in model.config.label2id.items()
            }
            num_base_labels = int(
                meta.get(
                    "num_base_labels",
                    len(base_id2label) if base_id2label else model.config.num_labels,
                )
            )

        processor = kwargs.get("processor")
        if processor is None:
            try:
                processor = LayoutLMv3Processor.from_pretrained(ckpt_dir, apply_ocr=False)
            except OSError:
                proc_cfg_path = ckpt_dir / "processor_config.json"
                if proc_cfg_path.exists():
                    proc_cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8"))
                    img_cfg = dict(proc_cfg.get("image_processor", proc_cfg))
                    img_cfg["apply_ocr"] = False
                    image_processor = LayoutLMv3ImageProcessor(**img_cfg)
                    tokenizer = LayoutLMv3TokenizerFast.from_pretrained(ckpt_dir)
                    processor = LayoutLMv3Processor(
                        image_processor=image_processor,
                        tokenizer=tokenizer,
                    )
                else:
                    fallback_name = meta.get("pretrained_model_name")
                    if not fallback_name:
                        raise
                    processor = LayoutLMv3Processor.from_pretrained(
                        str(fallback_name),
                        apply_ocr=False,
                    )

        tagger = cls(
            pretrained_model_name=str(meta.get("pretrained_model_name", ckpt_dir)),
            num_labels=num_base_labels,
            id2label=base_id2label,
            label2id=base_label2id,
            max_length=int(meta.get("max_length", 512)),
            stride=int(meta.get("stride", 128)),
            use_iob2_repair=bool(meta.get("use_iob2_repair", True)),
            use_word_pooling=use_word_pooling,
            use_o_context_split=use_o_context_split,
            num_msd=num_msd,
            head_dropout=head_dropout,
            bbox_jitter=int(meta.get("bbox_jitter", 0)),
            val_metric=str(meta.get("val_metric", "sf_macro_f1")),
            head_lr_multiplier=float(meta.get("head_lr_multiplier", 1.0)),
            lr_scheduler=str(meta.get("lr_scheduler", "linear")),
            label_smoothing=float(meta.get("label_smoothing", 0.0)),
            class_weight_power=float(meta.get("class_weight_power", 0.0)),
            class_weight_max=float(meta.get("class_weight_max", 2.0)),
            ema_decay=float(meta.get("ema_decay", 0.0)),
            model=model,
            processor=processor,
        )
        target_device = resolve_device(device)
        tagger.model.to(target_device)
        tagger.model.eval()
        return tagger
