"""BiLSTM-CRF sequence tagger built on shared WordCharEmbedding and LinearChainCRF."""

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
from idp_analytics.models.neural.embeddings import WordCharEmbedding
from idp_analytics.models.neural.trainer import move_batch_to_device, resolve_device


class BiLSTMCRF(nn.Module, BaseSequenceTagger):
    """Word + Char-CNN -> Bidirectional LSTM -> Linear-Chain CRF (or CE ablation)."""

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
        use_crf: bool = True,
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
        self.use_crf = use_crf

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
        )
        self.lstm = nn.LSTM(
            input_size=self.embedding.output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

        if use_crf:
            self.crf: LinearChainCRF | None = LinearChainCRF(num_labels)
        else:
            self.crf = None

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

        # Attached after loading or training for BaseSequenceTagger.predict / save
        self._vocab: Vocabulary | None = None
        self._label2id: dict[str, int] | None = None
        self._id2label: dict[str, str] | None = None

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
            "use_crf": self.use_crf,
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
    ) -> torch.Tensor:
        """Compute per-token emission logits `(batch, seq_len, num_labels)`."""
        emb = self.embedding(word_ids, char_ids)
        packed = pack_padded_sequence(
            emb,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=word_ids.shape[1],
        )
        return self.classifier(self.out_dropout(lstm_out))

    def compute_loss(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Compute CRF negative log-likelihood (or masked cross-entropy when `use_crf=False`)."""
        emissions = self.forward(batch["word_ids"], batch["char_ids"], batch["lengths"])
        mask = batch["attention_mask"].bool()
        tags = batch["label_ids"]

        if self.use_crf and self.crf is not None:
            return self.crf.neg_log_likelihood(emissions, tags, mask=mask)

        targets = torch.where(mask, tags, torch.full_like(tags, -100))
        return F.cross_entropy(
            emissions.view(-1, self.num_labels),
            targets.view(-1),
            weight=self.class_weights,
            ignore_index=-100,
        )

    @torch.no_grad()
    def decode(self, batch: Mapping[str, Any]) -> list[list[int]]:
        """Decode optimal tag ID sequences trimmed to each document's true length."""
        emissions = self.forward(batch["word_ids"], batch["char_ids"], batch["lengths"])
        mask = batch["attention_mask"].bool()

        if self.use_crf and self.crf is not None:
            return self.crf.decode(emissions, mask=mask)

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
                "BiLSTMCRF requires attached or explicitly passed `vocab` and `id2label`."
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
            "model_name": "bilstm_crf",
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
    ) -> BiLSTMCRF:
        """Restore a saved BiLSTMCRF checkpoint from disk."""
        resolved = resolve_path(checkpoint_path)
        if resolved.is_dir():
            resolved = resolved / "best_model.pt"
        target_device = resolve_device(device)
        ckpt = torch.load(resolved, map_location=target_device, weights_only=False)

        cfg = dict(ckpt["model_config"])
        state_dict = ckpt["model_state_dict"]
        class_weights = state_dict.get("class_weights")
        model = cls(**cfg, class_weights=class_weights)
        model.load_state_dict(state_dict)
        model.to(target_device)
        model.eval()

        if ckpt.get("vocab") is not None and ckpt.get("label2id") and ckpt.get("id2label"):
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
                id2label=ckpt["id2label"],
            )
        return model
