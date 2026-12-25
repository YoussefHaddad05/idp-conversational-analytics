"""Shared PyTorch training loop, EMA, samplers, and balanced weight helpers."""

from __future__ import annotations

import logging
import math
import random
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2
from torch.utils.data import DataLoader

from idp_analytics.config import resolve_path
from idp_analytics.data.pytorch_dataset import Vocabulary, collate_sequence_batch
from idp_analytics.evaluation.metrics import evaluate_bio_predictions, save_metrics_report
from idp_analytics.models.base import count_parameters

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Pin Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve runtime device (`auto` -> `cuda` if available else `cpu`)."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """Move all tensor fields in a collated batch dictionary onto `device`."""
    moved: dict[str, Any] = {}
    for key, val in batch.items():
        if isinstance(val, torch.Tensor):
            moved[key] = val.to(device)
        else:
            moved[key] = val
    return moved


def compute_balanced_class_weights(
    train_records: Sequence[Sequence[int]],
    num_labels: int,
    min_w: float = 0.5,
    max_w: float = 4.0,
) -> torch.Tensor:
    """Compute inverse-sqrt frequency class weights strictly from training label sequences."""
    if num_labels < 1:
        raise ValueError(f"num_labels must be >= 1, got {num_labels}")
    if min_w <= 0 or max_w < min_w:
        raise ValueError(f"Invalid weight bounds [{min_w}, {max_w}]")

    counts: Counter[int] = Counter()
    for seq in train_records:
        for lid in seq:
            idx = int(lid)
            if idx < 0 or idx >= num_labels:
                raise ValueError(f"Label ID {idx} out of range [0, {num_labels - 1}]")
            counts[idx] += 1

    raw = {c: 1.0 / math.sqrt(counts[c]) for c in range(num_labels) if counts[c] > 0}
    if not raw:
        return torch.ones(num_labels, dtype=torch.float32)

    mean_raw = sum(raw.values()) / float(len(raw))
    weights = torch.ones(num_labels, dtype=torch.float32)
    for c, r in raw.items():
        scaled = r / max(mean_raw, 1e-12)
        weights[c] = min(max(scaled, float(min_w)), float(max_w))
    return weights


def build_rare_entity_sample_weights(
    train_records: Sequence[Sequence[int]],
    id2label: Mapping[int | str, str],
    max_weight: float = 4.0,
) -> list[float]:
    """Compute per-document sampling weights boosting docs with rare entity classes."""
    if max_weight < 1.0:
        raise ValueError(f"max_weight must be >= 1.0, got {max_weight}")
    norm_id2label = {int(k): str(v) for k, v in id2label.items()}

    doc_entities: list[set[str]] = []
    doc_freq: Counter[str] = Counter()
    for seq in train_records:
        ents: set[str] = set()
        for lid in seq:
            tag = norm_id2label[int(lid)]
            if tag != "O" and "-" in tag:
                ents.add(tag.split("-", 1)[1])
        doc_entities.append(ents)
        for ent in ents:
            doc_freq[ent] += 1

    if not doc_freq:
        return [1.0] * len(train_records)

    median_df = float(np.median(list(doc_freq.values())))
    sample_weights: list[float] = []
    for ents in doc_entities:
        if not ents:
            sample_weights.append(1.0)
            continue
        min_df = min(doc_freq[ent] for ent in ents)
        w = median_df / float(max(1, min_df))
        sample_weights.append(min(max(w, 1.0), float(max_weight)))
    return sample_weights


class ModelEMA:
    """Exponential moving average tracker for floating-point model parameters."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.995,
        *,
        use_warmup: bool = False,
    ) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0.0, 1.0), got {decay}")
        self.decay = float(decay)
        self.use_warmup = bool(use_warmup)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad and param.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = (
            min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
            if self.use_warmup
            else self.decay
        )
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(eff_decay).add_(param.detach(), alpha=1.0 - eff_decay)

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA weights into `model` and restore raw weights on exit."""
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])


class NeuralSequenceTrainer:
    """Unified trainer for PyTorch sequence taggers exposing `compute_loss` and `decode`."""

    def __init__(
        self,
        model: nn.Module,
        vocab: Vocabulary,
        label2id: Mapping[str, int],
        id2label: Mapping[str, str] | Mapping[int, str],
        model_name: str,
        model_config: Mapping[str, Any],
        *,
        split_mode: str = "official",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        crf_weight_decay: float = 0.0,
        max_grad_norm: float = 5.0,
        max_epochs: int = 25,
        min_epochs: int = 1,
        patience: int = 5,
        scheduler_type: str = "plateau",
        warmup_ratio: float = 0.1,
        min_lr_ratio: float = 0.01,
        ema_decay: float = 0.0,
        device: str = "auto",
        use_amp: bool = True,
        seed: int = 42,
    ) -> None:
        if scheduler_type not in {"plateau", "cosine"}:
            raise ValueError(f"Unsupported scheduler_type: {scheduler_type!r}")
        set_seed(seed)
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.vocab = vocab
        self.label2id = {str(k): int(v) for k, v in label2id.items()}
        self.id2label = {str(k): str(v) for k, v in id2label.items()}
        self.model_name = model_name
        self.model_config = dict(model_config)
        self.split_mode = split_mode
        self.max_grad_norm = max_grad_norm
        self.max_epochs = max_epochs
        self.min_epochs = max(1, int(min_epochs))
        self.patience = patience
        self.scheduler_type = scheduler_type
        self.warmup_ratio = float(warmup_ratio)
        self.min_lr_ratio = float(min_lr_ratio)
        self.seed = seed

        # AMP is enabled only when running on CUDA
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        if crf_weight_decay > 0.0:
            crf_params: list[nn.Parameter] = []
            other_params: list[nn.Parameter] = []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if name.startswith("crf."):
                    crf_params.append(param)
                else:
                    other_params.append(param)
            param_groups: list[dict[str, Any]] = []
            if other_params:
                param_groups.append({"params": other_params, "weight_decay": weight_decay})
            if crf_params:
                param_groups.append({"params": crf_params, "weight_decay": crf_weight_decay})
            self.optimizer = torch.optim.AdamW(param_groups, lr=lr)
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )

        self.plateau_scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=0.5,
                patience=max(1, patience // 2),
            )
            if self.scheduler_type == "plateau"
            else None
        )
        self.scheduler = self.plateau_scheduler
        self.ema: ModelEMA | None = (
            ModelEMA(self.model, decay=ema_decay) if ema_decay > 0.0 else None
        )

    def _build_cosine_scheduler(self, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
        warmup_steps = int(total_steps * self.warmup_ratio)
        min_lr_ratio = self.min_lr_ratio

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            denom = max(1, total_steps - warmup_steps)
            progress = min(1.0, float(step - warmup_steps) / float(denom))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def _ids_to_tags(self, tag_id_seqs: list[list[int]]) -> list[list[str]]:
        return [[self.id2label[str(tid)] for tid in seq] for seq in tag_id_seqs]

    def _extract_true_tags(self, batch: Mapping[str, Any]) -> list[list[str]]:
        label_ids = batch["label_ids"].tolist()
        lengths = batch["lengths"].tolist()
        return [
            [self.id2label[str(tid)] for tid in seq[: int(length)]]
            for seq, length in zip(label_ids, lengths, strict=True)
        ]

    @torch.no_grad()
    def evaluate_loader(
        self,
        loader: DataLoader[Any],
        split_name: str,
        measure_per_doc_latency: bool = False,
        checkpoint_size_mb: float | None = None,
        latency_sample_docs: int = 200,
        compute_greedy_micro_f1: bool = False,
    ) -> dict[str, Any]:
        """Evaluate model on a DataLoader using strict seqeval BIO metrics."""
        self.model.eval()
        all_true: list[list[str]] = []
        all_pred: list[list[str]] = []
        all_greedy: list[list[str]] = []

        for raw_batch in loader:
            batch = move_batch_to_device(raw_batch, self.device)
            all_true.extend(self._extract_true_tags(batch))
            pred_id_seqs = self.model.decode(batch)
            all_pred.extend(self._ids_to_tags(pred_id_seqs))
            if compute_greedy_micro_f1:
                if hasattr(self.model, "decode_greedy"):
                    greedy_seqs = self.model.decode_greedy(batch)
                else:
                    greedy_seqs = pred_id_seqs
                all_greedy.extend(self._ids_to_tags(greedy_seqs))

        latencies_ms: list[float] | None = None
        if measure_per_doc_latency and len(loader.dataset) > 0:
            latencies_ms = []
            dataset = loader.dataset
            n_probe = min(len(dataset), latency_sample_docs)
            for idx in range(n_probe):
                single_batch = move_batch_to_device(
                    collate_sequence_batch([dataset[idx]]),
                    self.device,
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                self.model.decode(single_batch)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        report = evaluate_bio_predictions(
            true_tags=all_true,
            pred_tags=all_pred,
            model_name=self.model_name,
            split_name=split_name,
            split_mode=self.split_mode,
            latencies_ms=latencies_ms,
            param_count=count_parameters(self.model),
            checkpoint_size_mb=checkpoint_size_mb,
        )
        if compute_greedy_micro_f1 and all_greedy:
            greedy_f1 = float(
                f1_score(
                    all_true,
                    all_greedy,
                    mode="strict",
                    scheme=IOB2,
                    average="micro",
                    zero_division=0,
                )
            )
            report["greedy_micro_f1"] = round(greedy_f1, 6)
        return report

    def _save_checkpoint(
        self,
        checkpoint_path: Path,
        best_val_metrics: Mapping[str, Any],
        best_epoch: int,
    ) -> Path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "model_state_dict": self.model.state_dict(),
            "model_config": self.model_config,
            "vocab": {
                "min_freq": self.vocab.min_freq,
                "lowercase_words": self.vocab.lowercase_words,
                "word_vocab": self.vocab.word_vocab,
                "char_vocab": self.vocab.char_vocab,
            },
            "label2id": self.label2id,
            "id2label": self.id2label,
            "best_epoch": best_epoch,
            "best_val_metrics": dict(best_val_metrics),
        }
        torch.save(payload, checkpoint_path)
        return checkpoint_path

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        test_loader: DataLoader[Any] | None = None,
        checkpoint_dir: str | Path = "checkpoints",
        metrics_dir: str | Path = "reports/metrics",
    ) -> dict[str, Any]:
        """Train with early stopping on val `support_filtered_macro_f1`, then evaluate test."""
        ckpt_dir = resolve_path(checkpoint_dir) / self.model_name
        ckpt_path = ckpt_dir / "best_model.pt"

        step_scheduler: torch.optim.lr_scheduler.LambdaLR | None = None
        if self.scheduler_type == "cosine":
            total_steps = max(1, len(train_loader) * self.max_epochs)
            step_scheduler = self._build_cosine_scheduler(total_steps)
            self.scheduler = step_scheduler

        best_score = -1.0
        best_epoch = 0
        best_val_metrics: dict[str, Any] = {}
        epochs_no_improve = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            total_loss = 0.0
            num_batches = 0

            for raw_batch in train_loader:
                batch = move_batch_to_device(raw_batch, self.device)
                self.optimizer.zero_grad(set_to_none=True)

                if self.use_amp and self.scaler is not None:
                    with torch.amp.autocast("cuda"):
                        loss = self.model.compute_loss(batch)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    prev_scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    stepped = self.scaler.get_scale() >= prev_scale
                else:
                    loss = self.model.compute_loss(batch)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    stepped = True

                if stepped:
                    if step_scheduler is not None:
                        step_scheduler.step()
                    if self.ema is not None:
                        self.ema.update(self.model)

                total_loss += float(loss.detach().item())
                num_batches += 1

            avg_train_loss = total_loss / max(1, num_batches)

            if self.ema is not None:
                with self.ema.apply_to(self.model):
                    val_metrics = self.evaluate_loader(
                        val_loader,
                        split_name="val",
                        compute_greedy_micro_f1=True,
                    )
                    val_score = float(val_metrics["support_filtered_macro_f1"])
                    if val_score > best_score:
                        best_score = val_score
                        best_epoch = epoch
                        best_val_metrics = val_metrics
                        epochs_no_improve = 0
                        self._save_checkpoint(
                            ckpt_path, best_val_metrics=val_metrics, best_epoch=epoch
                        )
                    else:
                        epochs_no_improve += 1
            else:
                val_metrics = self.evaluate_loader(
                    val_loader,
                    split_name="val",
                    compute_greedy_micro_f1=True,
                )
                val_score = float(val_metrics["support_filtered_macro_f1"])
                if val_score > best_score:
                    best_score = val_score
                    best_epoch = epoch
                    best_val_metrics = val_metrics
                    epochs_no_improve = 0
                    self._save_checkpoint(
                        ckpt_path, best_val_metrics=val_metrics, best_epoch=epoch
                    )
                else:
                    epochs_no_improve += 1

            if self.plateau_scheduler is not None:
                self.plateau_scheduler.step(val_score)

            greedy_f1 = float(val_metrics.get("greedy_micro_f1", val_metrics["micro_f1"]))
            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f | val_micro_f1=%.4f | "
                "val_greedy_micro_f1=%.4f | val_sf_macro_f1=%.4f | lr=%.2e",
                epoch,
                self.max_epochs,
                avg_train_loss,
                val_metrics["micro_f1"],
                greedy_f1,
                val_score,
                self.optimizer.param_groups[0]["lr"],
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_train_loss, 6),
                    "val_micro_f1": val_metrics["micro_f1"],
                    "val_greedy_micro_f1": greedy_f1,
                    "val_support_filtered_macro_f1": val_score,
                }
            )

            if epoch >= self.min_epochs and epochs_no_improve >= self.patience:
                logger.info(
                    "Early stopping triggered at epoch %d (best epoch=%d, val_sf_macro_f1=%.4f).",
                    epoch,
                    best_epoch,
                    best_score,
                )
                break

        # Reload best checkpoint weights (already EMA-smoothed if ema_decay > 0)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])

        ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024) if ckpt_path.exists() else None
        result: dict[str, Any] = {
            "checkpoint_path": str(ckpt_path),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "history": history,
        }

        if test_loader is not None:
            test_metrics = self.evaluate_loader(
                test_loader,
                split_name="test",
                measure_per_doc_latency=True,
                checkpoint_size_mb=ckpt_size_mb,
            )
            test_metrics["metadata"] = {
                "best_epoch": best_epoch,
                "best_val_support_filtered_macro_f1": best_score,
                "checkpoint_path": str(ckpt_path),
            }
            metrics_path = resolve_path(metrics_dir) / f"{self.model_name}_{self.split_mode}.json"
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
