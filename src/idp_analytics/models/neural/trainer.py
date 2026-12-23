"""Shared PyTorch training loop for BiRNN, BiLSTM-CRF, and BiGRU-CRF taggers."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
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
        split_mode: str = "inter",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 5.0,
        max_epochs: int = 25,
        patience: int = 5,
        device: str = "auto",
        use_amp: bool = True,
        seed: int = 42,
    ) -> None:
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
        self.patience = patience
        self.seed = seed

        # AMP is enabled only when running on CUDA
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=max(1, patience // 2),
        )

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
    ) -> dict[str, Any]:
        """Evaluate model on a DataLoader using strict seqeval BIO metrics."""
        self.model.eval()
        all_true: list[list[str]] = []
        all_pred: list[list[str]] = []

        for raw_batch in loader:
            batch = move_batch_to_device(raw_batch, self.device)
            all_true.extend(self._extract_true_tags(batch))
            pred_id_seqs = self.model.decode(batch)
            all_pred.extend(self._ids_to_tags(pred_id_seqs))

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

        return evaluate_bio_predictions(
            true_tags=all_true,
            pred_tags=all_pred,
            model_name=self.model_name,
            split_name=split_name,
            split_mode=self.split_mode,
            latencies_ms=latencies_ms,
            param_count=count_parameters(self.model),
            checkpoint_size_mb=checkpoint_size_mb,
        )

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
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss = self.model.compute_loss(batch)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()

                total_loss += float(loss.detach().item())
                num_batches += 1

            avg_train_loss = total_loss / max(1, num_batches)
            val_metrics = self.evaluate_loader(val_loader, split_name="val")
            val_score = float(val_metrics["support_filtered_macro_f1"])
            self.scheduler.step(val_score)

            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f | val_micro_f1=%.4f | val_sf_macro_f1=%.4f | lr=%.2e",
                epoch,
                self.max_epochs,
                avg_train_loss,
                val_metrics["micro_f1"],
                val_score,
                self.optimizer.param_groups[0]["lr"],
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_train_loss, 6),
                    "val_micro_f1": val_metrics["micro_f1"],
                    "val_support_filtered_macro_f1": val_score,
                }
            )

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                self._save_checkpoint(ckpt_path, best_val_metrics=val_metrics, best_epoch=epoch)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info(
                        "Early stopping triggered at epoch %d (best epoch=%d, val_sf_macro_f1=%.4f).",
                        epoch,
                        best_epoch,
                        best_score,
                    )
                    break

        # Reload best checkpoint weights for final evaluation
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
