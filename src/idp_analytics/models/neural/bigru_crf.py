"""BiGRU-CRF sequence tagger built on shared WordCharEmbedding and LinearChainCRF."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from idp_analytics.config import resolve_path
from idp_analytics.data.pytorch_dataset import Vocabulary, collate_sequence_batch
from idp_analytics.models.base import BaseSequenceTagger
from idp_analytics.models.neural.crf import LinearChainCRF
from idp_analytics.models.neural.embeddings import (
    LEXICAL_FEATURE_DIM,
    LockedDropout,
    WordCharEmbedding,
    extract_lexical_features,
)
from idp_analytics.models.neural.trainer import move_batch_to_device, resolve_device

_LEGACY_OPTIONAL_CRF_BUFFERS = {"crf.allowed_start", "crf.allowed_transitions"}


class BiGRUCRF(nn.Module, BaseSequenceTagger):
    """Word + Char-CNN (+ Lexical) -> Bidirectional GRU -> Linear-Chain CRF."""

    model_name = "bigru_crf"

    def __init__(
        self,
        vocab_size: int,
        char_vocab_size: int,
        num_labels: int,
        *,
        word_emb_dim: int = 128,
        char_emb_dim: int = 32,
        char_num_filters: int = 64,
        char_kernel_sizes: Sequence[int] = (3, 4, 5),
        use_char_cnn: bool = True,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        word_dropout: float = 0.0,
        use_lexical_features: bool = False,
        lexical_proj_dim: int = 32,
        use_crf: bool = True,
        use_iob2_constraints: bool = False,
        use_layer_norm: bool = False,
        use_locked_dropout: bool = False,
        aux_ce_weight: float = 0.0,
        aux_ce_label_smoothing: float = 0.0,
        id2label: Mapping[int | str, str] | None = None,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.char_vocab_size = char_vocab_size
        self.num_labels = num_labels
        self.word_emb_dim = word_emb_dim
        self.char_emb_dim = char_emb_dim
        self.char_num_filters = char_num_filters
        self.char_kernel_sizes = list(char_kernel_sizes)
        self.use_char_cnn = use_char_cnn
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.word_dropout = word_dropout
        self.use_lexical_features = use_lexical_features
        self.lexical_proj_dim = lexical_proj_dim
        self.use_crf = use_crf
        self.use_iob2_constraints = use_iob2_constraints
        self.use_layer_norm = bool(use_layer_norm)
        self.use_locked_dropout = bool(use_locked_dropout)
        self.aux_ce_weight = float(aux_ce_weight)
        self.aux_ce_label_smoothing = float(aux_ce_label_smoothing)

        self.embedding = WordCharEmbedding(
            vocab_size=vocab_size,
            word_emb_dim=word_emb_dim,
            char_vocab_size=char_vocab_size,
            char_emb_dim=char_emb_dim,
            char_num_filters=char_num_filters,
            char_kernel_sizes=self.char_kernel_sizes,
            use_char_cnn=use_char_cnn,
            dropout=dropout,
            padding_idx=Vocabulary.PAD_ID,
            word_dropout=word_dropout,
            use_lexical_features=use_lexical_features,
            lexical_feat_dim=LEXICAL_FEATURE_DIM,
            lexical_proj_dim=lexical_proj_dim,
            use_layer_norm=self.use_layer_norm,
            use_locked_dropout=self.use_locked_dropout,
        )
        self.gru = nn.GRU(
            input_size=self.embedding.output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.gru_layer_norm: nn.LayerNorm | None = (
            nn.LayerNorm(hidden_dim * 2) if self.use_layer_norm else None
        )
        self.out_dropout: nn.Module = (
            LockedDropout(dropout) if self.use_locked_dropout else nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

        if use_crf:
            crf_id2label = id2label if use_iob2_constraints else None
            self.crf: LinearChainCRF | None = LinearChainCRF(num_labels, id2label=crf_id2label)
        else:
            self.crf = None

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

        # Attached after loading or training for BaseSequenceTagger.predict / save
        self._vocab: Vocabulary | None = None
        self._label2id: dict[str, int] | None = None
        self._id2label: dict[str, str] | None = (
            {str(k): str(v) for k, v in id2label.items()} if id2label is not None else None
        )

    def model_config(self) -> dict[str, Any]:
        """Return constructor hyperparameters for checkpoint serialization."""
        return {
            "vocab_size": self.vocab_size,
            "char_vocab_size": self.char_vocab_size,
            "num_labels": self.num_labels,
            "word_emb_dim": self.word_emb_dim,
            "char_emb_dim": self.char_emb_dim,
            "char_num_filters": self.char_num_filters,
            "char_kernel_sizes": self.char_kernel_sizes,
            "use_char_cnn": self.use_char_cnn,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
            "word_dropout": self.word_dropout,
            "use_lexical_features": self.use_lexical_features,
            "lexical_proj_dim": self.lexical_proj_dim,
            "use_crf": self.use_crf,
            "use_iob2_constraints": self.use_iob2_constraints,
            "use_layer_norm": self.use_layer_norm,
            "use_locked_dropout": self.use_locked_dropout,
            "aux_ce_weight": self.aux_ce_weight,
            "aux_ce_label_smoothing": self.aux_ce_label_smoothing,
        }

    def attach_artifacts(
        self,
        vocab: Vocabulary,
        label2id: Mapping[str, int],
        id2label: Mapping[str, str] | Mapping[int, str],
    ) -> None:
        """Attach vocabulary and label maps for standalone inference & saving."""
        self._vocab = vocab
        self._label2id = {str(k): int(v) for k, v in label2id.items()}
        self._id2label = {str(k): str(v) for k, v in id2label.items()}

    def forward(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        lengths: torch.Tensor,
        tokens: Sequence[Sequence[str]] | None = None,
        lexical_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-token emission logits `(batch, seq_len, num_labels)`."""
        lex_feats = lexical_features
        if self.use_lexical_features and lex_feats is None:
            if tokens is None:
                raise ValueError(
                    "Either `tokens` or `lexical_features` must be passed when "
                    "use_lexical_features=True."
                )
            lex_feats = extract_lexical_features(
                tokens_batch=tokens,
                max_len=int(word_ids.shape[1]),
                device=word_ids.device,
            )

        emb = self.embedding(word_ids, char_ids, lexical_features=lex_feats)
        packed = pack_padded_sequence(
            emb,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        gru_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=word_ids.shape[1],
        )
        if self.gru_layer_norm is not None:
            gru_out = self.gru_layer_norm(gru_out)
        return self.classifier(self.out_dropout(gru_out))

    def compute_loss(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Compute CRF NLL (+ optional auxiliary calibrated CE) or pure CE when `use_crf=False`."""
        emissions = self.forward(
            batch["word_ids"],
            batch["char_ids"],
            batch["lengths"],
            tokens=batch.get("tokens"),
            lexical_features=batch.get("lexical_features"),
        )
        mask = batch["attention_mask"].bool()
        tags = batch["label_ids"]
        targets = torch.where(mask, tags, torch.full_like(tags, -100))

        if self.use_crf and self.crf is not None:
            crf_loss = self.crf.neg_log_likelihood(emissions, tags, mask=mask)
            if self.aux_ce_weight > 0.0:
                ce_loss = F.cross_entropy(
                    emissions.float().view(-1, self.num_labels),
                    targets.view(-1),
                    weight=self.class_weights,
                    ignore_index=-100,
                    label_smoothing=self.aux_ce_label_smoothing,
                )
                return crf_loss + self.aux_ce_weight * ce_loss
            return crf_loss

        return F.cross_entropy(
            emissions.float().view(-1, self.num_labels),
            targets.view(-1),
            weight=self.class_weights,
            ignore_index=-100,
            label_smoothing=self.aux_ce_label_smoothing,
        )

    @torch.no_grad()
    def decode(self, batch: Mapping[str, Any]) -> list[list[int]]:
        """Decode optimal tag ID sequences trimmed to each document's true length."""
        emissions = self.forward(
            batch["word_ids"],
            batch["char_ids"],
            batch["lengths"],
            tokens=batch.get("tokens"),
            lexical_features=batch.get("lexical_features"),
        )
        mask = batch["attention_mask"].bool()

        if self.use_crf and self.crf is not None:
            return self.crf.decode(emissions, mask=mask)

        preds = emissions.argmax(dim=-1)
        lengths = batch["lengths"].tolist()
        return [preds[i, : int(length)].tolist() for i, length in enumerate(lengths)]

    @torch.no_grad()
    def decode_greedy(self, batch: Mapping[str, Any]) -> list[list[int]]:
        """Decode raw emission argmax IDs (diagnostic for emission calibration)."""
        emissions = self.forward(
            batch["word_ids"],
            batch["char_ids"],
            batch["lengths"],
            tokens=batch.get("tokens"),
            lexical_features=batch.get("lexical_features"),
        )
        preds = emissions.argmax(dim=-1)
        lengths = batch["lengths"].tolist()
        return [preds[i, : int(length)].tolist() for i, length in enumerate(lengths)]

    @torch.no_grad()
    def predict_tokens(
        self,
        tokens_list: Sequence[Sequence[str]],
        vocab: Vocabulary,
        id2label: Mapping[str, str] | Mapping[int, str],
        device: str | torch.device = "auto",
        batch_size: int = 32,
        max_word_len: int = 32,
    ) -> list[list[str]]:
        """Run batched inference on raw word token sequences and return BIO tag strings."""
        target_device = (
            device if isinstance(device, torch.device) else resolve_device(device)
        )
        self.to(target_device)
        self.eval()
        str_id2label = {str(k): str(v) for k, v in id2label.items()}

        all_preds: list[list[str]] = []
        for start in range(0, len(tokens_list), batch_size):
            chunk = tokens_list[start : start + batch_size]
            items = []
            for idx, toks in enumerate(chunk):
                tok_strs = [str(t) for t in toks]
                items.append(
                    {
                        "sample_id": str(start + idx),
                        "word_ids": vocab.encode_words(tok_strs),
                        "char_ids": vocab.encode_chars(tok_strs, max_word_len=max_word_len),
                        "label_ids": [0] * len(tok_strs),
                        "length": len(tok_strs),
                        "tokens": tok_strs,
                    }
                )
            batch = move_batch_to_device(collate_sequence_batch(items), target_device)
            pred_ids = self.decode(batch)
            for seq in pred_ids:
                all_preds.append([str_id2label[str(tid)] for tid in seq])
        return all_preds

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Train using NeuralSequenceTrainer (delegates to shared trainer)."""
        from idp_analytics.models.neural.trainer import NeuralSequenceTrainer

        trainer: NeuralSequenceTrainer | None = kwargs.pop("trainer", None)
        if trainer is not None:
            return trainer.fit(*args, **kwargs)
        raise ValueError(
            "Pass a configured NeuralSequenceTrainer via `trainer=...` or use `scripts/train.py`."
        )

    def predict(
        self,
        tokens_list: Sequence[Sequence[str]],
        **kwargs: Any,
    ) -> list[list[str]]:
        """Predict BIO tag sequences using attached or explicitly passed vocab/id2label."""
        vocab = kwargs.get("vocab", self._vocab)
        id2label = kwargs.get("id2label", self._id2label)
        if vocab is None or id2label is None:
            raise RuntimeError(
                "BiGRUCRF requires attached or explicitly passed `vocab` and `id2label`."
            )
        return self.predict_tokens(
            tokens_list=tokens_list,
            vocab=vocab,
            id2label=id2label,
            device=kwargs.get("device", "auto"),
            batch_size=int(kwargs.get("batch_size", 32)),
            max_word_len=int(kwargs.get("max_word_len", 32)),
        )

    def save(self, output_dir: str | Path) -> Path:
        """Save model weights, config, vocabulary, and label mapping to `best_model.pt`."""
        resolved_dir = resolve_path(output_dir)
        resolved_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = resolved_dir / "best_model.pt"
        vocab_payload = None
        if self._vocab is not None:
            vocab_payload = {
                "min_freq": self._vocab.min_freq,
                "lowercase_words": self._vocab.lowercase_words,
                "word_vocab": self._vocab.word_vocab,
                "char_vocab": self._vocab.char_vocab,
            }
        payload = {
            "model_name": self.model_name,
            "model_state_dict": self.state_dict(),
            "model_config": self.model_config(),
            "vocab": vocab_payload,
            "label2id": self._label2id,
            "id2label": self._id2label,
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str = "auto",
        **kwargs: Any,
    ) -> BiGRUCRF:
        """Restore a saved BiGRUCRF checkpoint from disk (v1, v2, and v3 compatible)."""
        resolved = resolve_path(checkpoint_path)
        if resolved.is_dir():
            resolved = resolved / "best_model.pt"
        target_device = resolve_device(device)
        ckpt = torch.load(resolved, map_location=target_device, weights_only=False)

        cfg = dict(ckpt["model_config"])
        state_dict = ckpt["model_state_dict"]
        class_weights = state_dict.get("class_weights")
        id2label = ckpt.get("id2label")
        crf_id2label = id2label if cfg.get("use_iob2_constraints", False) else None

        model = cls(**cfg, class_weights=class_weights, id2label=crf_id2label)

        is_legacy_v1 = (
            model.use_crf
            and "crf.allowed_start" not in state_dict
            and "crf.allowed_transitions" not in state_dict
        )
        if is_legacy_v1:
            incompatible = model.load_state_dict(state_dict, strict=False)
            unexpected = incompatible.unexpected_keys
            missing = [
                k for k in incompatible.missing_keys if k not in _LEGACY_OPTIONAL_CRF_BUFFERS
            ]
            if unexpected or missing:
                raise RuntimeError(
                    f"Legacy checkpoint mismatch: missing={missing}, unexpected={unexpected}"
                )
        else:
            model.load_state_dict(state_dict, strict=True)

        model.to(target_device)
        model.eval()

        if ckpt.get("vocab") is not None and ckpt.get("label2id") and id2label:
            v_data = ckpt["vocab"]
            vocab = Vocabulary(
                min_freq=int(v_data["min_freq"]),
                lowercase_words=bool(v_data["lowercase_words"]),
            )
            vocab.word_vocab = {str(k): int(v) for k, v in v_data["word_vocab"].items()}
            vocab.char_vocab = {str(k): int(v) for k, v in v_data["char_vocab"].items()}
            vocab.id_to_word = {idx: tok for tok, idx in vocab.word_vocab.items()}
            vocab.id_to_char = {idx: ch for ch, idx in vocab.char_vocab.items()}
            model.attach_artifacts(
                vocab=vocab,
                label2id=ckpt["label2id"],
                id2label=id2label,
            )
        return model
