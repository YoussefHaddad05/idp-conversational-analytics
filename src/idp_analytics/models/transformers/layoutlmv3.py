"""LayoutLMv3 multimodal sequence tagger for receipt/invoice BIO extraction."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3ImageProcessor,
    LayoutLMv3Processor,
    LayoutLMv3TokenizerFast,
)

from idp_analytics.config import load_dataset_config, resolve_path
from idp_analytics.data.bio_converter import load_labels_json
from idp_analytics.evaluation.metrics import evaluate_bio_predictions, save_metrics_report
from idp_analytics.models.base import BaseSequenceTagger, count_parameters
from idp_analytics.models.neural.trainer import move_batch_to_device, resolve_device, set_seed

logger = logging.getLogger(__name__)

_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}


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

    aligned: list[int] = []
    prev_wid: int | None = None
    for pos, wid in enumerate(word_ids):
        if wid is None:
            aligned.append(ignore_index)
        elif wid != prev_wid:
            # Guard split-word continuation tails at the start of overflowing chunks
            if (
                chunk_idx > 0
                and pos == first_valid_pos
                and seen_words is not None
                and wid in seen_words
            ):
                aligned.append(ignore_index)
            else:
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
        item: dict[str, Any] = {
            "chunk_idx": chunk_idx,
            "input_ids": input_ids[chunk_idx],
            "attention_mask": attention_mask[chunk_idx],
            "bbox": bbox_tensor[chunk_idx],
            "pixel_values": pixel_values[chunk_idx],
            "word_ids": word_ids,
        }
        if label_ids is not None:
            aligned = align_word_labels_to_subwords(
                word_ids,
                label_ids,
                seen_words=seen_words,
                chunk_idx=chunk_idx,
            )
            item["labels"] = torch.tensor(aligned, dtype=torch.long)
        seen_words.update(w for w in word_ids if w is not None)
        chunks.append(item)
    return chunks


class _LayoutLMv3ChunkDataset(Dataset[dict[str, torch.Tensor]]):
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
    ) -> None:
        self.records = list(records)
        self.processor = processor
        self.max_length = max_length
        self.stride = stride
        self.raw_dir = raw_dir
        self.cache_features = cache_features
        self.samples: list[dict[str, Any]] = []

        for doc_idx, rec in enumerate(self.records):
            image = (
                rec["image"].convert("RGB")
                if rec.get("image") is not None
                else load_rgb_image(rec["image_path"], raw_dir=raw_dir)
            )
            chunks = _encode_document_chunks(
                processor,
                image=image,
                tokens=rec["tokens"],
                bboxes=rec["bboxes"],
                max_length=max_length,
                stride=stride,
                label_ids=rec["label_ids"],
            )
            for ch in chunks:
                if self.cache_features:
                    self.samples.append(
                        {
                            "input_ids": ch["input_ids"],
                            "attention_mask": ch["attention_mask"],
                            "bbox": ch["bbox"],
                            "pixel_values": ch["pixel_values"],
                            "labels": ch["labels"],
                        }
                    )
                else:
                    self.samples.append(
                        {
                            "doc_idx": doc_idx,
                            "chunk_idx": ch["chunk_idx"],
                            "input_ids": ch["input_ids"],
                            "attention_mask": ch["attention_mask"],
                            "bbox": ch["bbox"],
                            "labels": ch["labels"],
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        entry = self.samples[idx]
        if self.cache_features:
            return entry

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
        return {
            "input_ids": entry["input_ids"],
            "attention_mask": entry["attention_mask"],
            "bbox": entry["bbox"],
            "pixel_values": pv,
            "labels": entry["labels"],
        }


def _collate_chunks(batch: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = ("input_ids", "attention_mask", "bbox", "pixel_values", "labels")
    return {
        k: torch.stack([item[k] for item in batch], dim=0)
        for k in keys
        if k in batch[0]
    }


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
        model: LayoutLMv3ForTokenClassification | None = None,
        processor: Any | None = None,
    ) -> None:
        self.pretrained_model_name = pretrained_model_name
        self.max_length = int(max_length)
        self.stride = int(stride)
        self.use_iob2_repair = bool(use_iob2_repair)

        if id2label is None or label2id is None:
            labels_cfg = load_labels_json()
            id2label = labels_cfg["id2label"]
            label2id = labels_cfg["label2id"]

        self._id2label: dict[str, str] = {str(k): str(v) for k, v in id2label.items()}
        self._label2id: dict[str, int] = {str(k): int(v) for k, v in label2id.items()}
        self.num_labels = int(num_labels if num_labels is not None else len(self._id2label))

        if processor is not None:
            self.processor = processor
        else:
            self.processor = LayoutLMv3Processor.from_pretrained(
                pretrained_model_name,
                apply_ocr=False,
            )

        if model is not None:
            self.model = model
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

        # Best (not_split_tail, context_margin) -> predicted label ID per (doc_idx, word_idx)
        doc_word_scores: list[dict[int, tuple[tuple[int, int], int]]] = [
            {} for _ in range(len(tokens_list))
        ]
        prev_chunk_words_by_doc: dict[int, set[int]] = {}

        for start in range(0, len(all_chunks), batch_size):
            batch_chunks = all_chunks[start : start + batch_size]
            batch = move_batch_to_device(
                {
                    "input_ids": torch.stack([c["input_ids"] for c in batch_chunks], dim=0),
                    "attention_mask": torch.stack(
                        [c["attention_mask"] for c in batch_chunks], dim=0
                    ),
                    "bbox": torch.stack([c["bbox"] for c in batch_chunks], dim=0),
                    "pixel_values": torch.stack([c["pixel_values"] for c in batch_chunks], dim=0),
                },
                target_device,
            )
            outputs = self.model(**batch)
            pred_ids = outputs.logits.argmax(dim=-1).cpu().tolist()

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
                self._id2label.get(str(word_map[w][1]), default_o_tag)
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
        weight_decay: float = 0.01,
        scheduler_type: str = "linear",
        warmup_ratio: float = 0.1,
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
        """Fine-tune LayoutLMv3 on WildReceipt records with val SF-Macro-F1 checkpointing."""
        set_seed(seed)
        target_device = resolve_device(device)
        self.model.to(target_device)

        use_amp = bool(fp16 and target_device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        train_ds = _LayoutLMv3ChunkDataset(
            train_records,
            self.processor,
            max_length=self.max_length,
            stride=self.stride,
            raw_dir=raw_dir,
            cache_features=cache_features,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_collate_chunks,
        )

        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        grouped_params = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)
                ],
                "weight_decay": float(weight_decay),
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(grouped_params, lr=float(lr))

        eff_accum = max(1, int(grad_accum_steps))
        steps_per_epoch = max(1, math.ceil(len(train_loader) / eff_accum))
        total_steps = max(1, steps_per_epoch * int(max_epochs))
        warmup_steps = int(total_steps * float(warmup_ratio))

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            denom = max(1, total_steps - warmup_steps)
            progress = min(1.0, float(step - warmup_steps) / float(denom))
            if scheduler_type == "cosine":
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
            return max(0.0, 1.0 - progress)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        ckpt_dir = resolve_path(checkpoint_dir) / self.MODEL_NAME
        best_score = -1.0
        best_epoch = 0
        best_val_metrics: dict[str, Any] = {}
        epochs_no_improve = 0
        history: list[dict[str, Any]] = []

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
                        out = self.model(**batch)
                        loss = out.loss / float(eff_accum)
                    scaler.scale(loss).backward()
                    total_loss += float(out.loss.detach().item())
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
                else:
                    out = self.model(**batch)
                    loss = out.loss / float(eff_accum)
                    loss.backward()
                    total_loss += float(out.loss.detach().item())
                    num_batches += 1
                    if is_accum_boundary:
                        nn.utils.clip_grad_norm_(self.model.parameters(), float(max_grad_norm))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()

            avg_loss = total_loss / max(1, num_batches)
            val_metrics = self._evaluate_records(
                val_records,
                split_name="val",
                split_mode=split_mode,
                device=target_device,
                batch_size=eval_batch_size,
                raw_dir=raw_dir,
            )
            val_score = float(val_metrics["support_filtered_macro_f1"])

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                self.save(ckpt_dir)
            else:
                epochs_no_improve += 1

            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f | val_micro_f1=%.4f | "
                "val_sf_macro_f1=%.4f | lr=%.2e",
                epoch,
                max_epochs,
                avg_loss,
                val_metrics["micro_f1"],
                val_score,
                optimizer.param_groups[0]["lr"],
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_loss, 6),
                    "val_micro_f1": val_metrics["micro_f1"],
                    "val_support_filtered_macro_f1": val_score,
                }
            )

            if epoch >= int(min_epochs) and epochs_no_improve >= int(patience):
                logger.info(
                    "Early stopping triggered at epoch %d (best epoch=%d, val_sf_macro_f1=%.4f).",
                    epoch,
                    best_epoch,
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
                    "best_val_support_filtered_macro_f1": best_score,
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
        """Persist HF model (`save_pretrained`), processor, and tagger metadata."""
        ckpt_dir = resolve_path(output_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(ckpt_dir)
        if hasattr(self.processor, "save_pretrained"):
            self.processor.save_pretrained(ckpt_dir)

        meta = {
            "model_name": self.MODEL_NAME,
            "pretrained_model_name": self.pretrained_model_name,
            "num_labels": self.num_labels,
            "max_length": self.max_length,
            "stride": self.stride,
            "use_iob2_repair": self.use_iob2_repair,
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
        """Restore a saved LayoutLMv3Tagger directory via `from_pretrained()`."""
        ckpt_dir = resolve_path(checkpoint_path)
        meta_path = ckpt_dir / "tagger_config.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        model = LayoutLMv3ForTokenClassification.from_pretrained(ckpt_dir)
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

        id2label = meta.get("id2label") or {
            str(k): str(v) for k, v in model.config.id2label.items()
        }
        label2id = meta.get("label2id") or {
            str(k): int(v) for k, v in model.config.label2id.items()
        }

        tagger = cls(
            pretrained_model_name=str(meta.get("pretrained_model_name", ckpt_dir)),
            num_labels=int(meta.get("num_labels", model.config.num_labels)),
            id2label=id2label,
            label2id=label2id,
            max_length=int(meta.get("max_length", 512)),
            stride=int(meta.get("stride", 128)),
            use_iob2_repair=bool(meta.get("use_iob2_repair", True)),
            model=model,
            processor=processor,
        )
        target_device = resolve_device(device)
        tagger.model.to(target_device)
        tagger.model.eval()
        return tagger
