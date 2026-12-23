"""Shared word + Char-CNN + lexical shape embeddings and LockedDropout."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from idp_analytics.data.pytorch_dataset import Vocabulary

LEXICAL_FEATURE_DIM = 16
_CURRENCY_CODES = frozenset({"USD", "EUR", "GBP", "INR", "AUD", "CAD"})
_CURRENCY_SYMBOLS = ("$", "€", "£")


class LockedDropout(nn.Module):
    """Variational dropout applying an identical channel mask across all timesteps."""

    def __init__(self, p: float = 0.3) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout probability must be in [0.0, 1.0), got {p}")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = x.new_empty((x.shape[0], 1, x.shape[2])).bernoulli_(keep_prob) / keep_prob
        return x * mask


def extract_lexical_features(
    tokens_batch: Sequence[Sequence[str]],
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute 16 text-only orthographic & positional features `(B, max_len, 16)`."""
    batch_size = len(tokens_batch)
    feats = torch.zeros((batch_size, max_len, LEXICAL_FEATURE_DIM), dtype=torch.float32)

    for b_idx, tokens in enumerate(tokens_batch):
        doc_len = min(len(tokens), max_len)
        denom = max(1, len(tokens) - 1)
        for t_idx in range(doc_len):
            tok = str(tokens[t_idx])
            tok_len = len(tok)
            has_alpha = any(c.isalpha() for c in tok)
            has_upper = any(c.isupper() for c in tok)
            has_lower = any(c.islower() for c in tok)
            num_digits = sum(c.isdigit() for c in tok)
            is_title = tok.istitle()

            is_upper = 1.0 if (has_alpha and tok.isupper()) else 0.0
            is_lower = 1.0 if (has_alpha and tok.islower()) else 0.0
            is_mixed = 1.0 if (has_upper and has_lower and not is_title) else 0.0

            all_alpha = 1.0 if (tok_len > 0 and tok.isalpha()) else 0.0
            all_digits = 1.0 if (tok_len > 0 and tok.isdigit()) else 0.0
            has_digit = 1.0 if num_digits > 0 else 0.0
            digit_ratio = float(num_digits) / max(1, tok_len)

            has_hyphen = 1.0 if "-" in tok else 0.0
            has_slash = 1.0 if "/" in tok else 0.0
            has_comma = 1.0 if "," in tok else 0.0
            ends_with_comma = 1.0 if tok.endswith(",") else 0.0
            has_dot_or_colon = 1.0 if ("." in tok or ":" in tok) else 0.0

            cleaned_upper = tok.strip(".,:;()").upper()
            is_currency = (
                1.0
                if (cleaned_upper in _CURRENCY_CODES or any(sym in tok for sym in _CURRENCY_SYMBOLS))
                else 0.0
            )
            norm_char_len = min(tok_len, 20) / 20.0
            rel_doc_pos = float(t_idx) / float(denom)

            feats[b_idx, t_idx, 0] = is_upper
            feats[b_idx, t_idx, 1] = 1.0 if is_title else 0.0
            feats[b_idx, t_idx, 2] = is_lower
            feats[b_idx, t_idx, 3] = is_mixed
            feats[b_idx, t_idx, 4] = all_alpha
            feats[b_idx, t_idx, 5] = all_digits
            feats[b_idx, t_idx, 6] = has_digit
            feats[b_idx, t_idx, 7] = digit_ratio
            feats[b_idx, t_idx, 8] = has_hyphen
            feats[b_idx, t_idx, 9] = has_slash
            feats[b_idx, t_idx, 10] = has_comma
            feats[b_idx, t_idx, 11] = ends_with_comma
            feats[b_idx, t_idx, 12] = has_dot_or_colon
            feats[b_idx, t_idx, 13] = is_currency
            feats[b_idx, t_idx, 14] = norm_char_len
            feats[b_idx, t_idx, 15] = rel_doc_pos

    return feats.to(device)


class WordCharEmbedding(nn.Module):
    """Concatenated word, Char-CNN, and optional lexical-shape representations."""

    def __init__(
        self,
        vocab_size: int,
        word_emb_dim: int = 128,
        char_vocab_size: int = 0,
        char_emb_dim: int = 32,
        char_num_filters: int = 64,
        char_kernel_sizes: Sequence[int] = (3, 4, 5),
        use_char_cnn: bool = True,
        dropout: float = 0.3,
        padding_idx: int = 0,
        word_dropout: float = 0.0,
        use_lexical_features: bool = False,
        lexical_feat_dim: int = LEXICAL_FEATURE_DIM,
        lexical_proj_dim: int = 32,
        use_layer_norm: bool = False,
        use_locked_dropout: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= word_dropout < 1.0:
            raise ValueError(f"word_dropout must be in [0.0, 1.0), got {word_dropout}")

        self.padding_idx = padding_idx
        self.word_dropout = float(word_dropout)
        self.word_emb = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=word_emb_dim,
            padding_idx=padding_idx,
        )
        self.use_char_cnn = bool(use_char_cnn and char_vocab_size > 0)
        self.use_lexical_features = bool(use_lexical_features)
        self.use_layer_norm = bool(use_layer_norm)
        self.use_locked_dropout = bool(use_locked_dropout)
        self.dropout: nn.Module = (
            LockedDropout(dropout) if self.use_locked_dropout else nn.Dropout(dropout)
        )

        total_dim = word_emb_dim

        if self.use_char_cnn:
            self.char_emb = nn.Embedding(
                num_embeddings=char_vocab_size,
                embedding_dim=char_emb_dim,
                padding_idx=padding_idx,
            )
            self.char_convs = nn.ModuleList(
                [
                    nn.Conv1d(
                        in_channels=char_emb_dim,
                        out_channels=char_num_filters,
                        kernel_size=k,
                        padding=k // 2,
                    )
                    for k in char_kernel_sizes
                ]
            )
            self.char_out_dim = len(char_kernel_sizes) * char_num_filters
            total_dim += self.char_out_dim
        else:
            self.char_emb = None
            self.char_convs = nn.ModuleList()
            self.char_out_dim = 0

        if self.use_lexical_features:
            self.lexical_proj: nn.Module | None = nn.Sequential(
                nn.Linear(lexical_feat_dim, lexical_proj_dim),
                nn.ReLU(),
            )
            total_dim += lexical_proj_dim
        else:
            self.lexical_proj = None

        self.output_dim = total_dim
        self.layer_norm: nn.LayerNorm | None = (
            nn.LayerNorm(self.output_dim) if self.use_layer_norm else None
        )

    def _apply_word_dropout(self, word_ids: torch.Tensor) -> torch.Tensor:
        if not self.training or self.word_dropout <= 0.0:
            return word_ids
        drop_mask = (
            torch.rand(word_ids.shape, device=word_ids.device, dtype=torch.float32)
            < self.word_dropout
        ) & (word_ids != self.padding_idx)
        return torch.where(drop_mask, torch.full_like(word_ids, Vocabulary.UNK_ID), word_ids)

    def forward(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor | None = None,
        lexical_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute token representations of shape `(batch, seq_len, output_dim)`."""
        eff_word_ids = self._apply_word_dropout(word_ids)
        parts: list[torch.Tensor] = [self.word_emb(eff_word_ids)]

        if self.use_char_cnn:
            if char_ids is None:
                raise ValueError("char_ids must be provided when use_char_cnn=True.")
            batch_size, seq_len, word_len = char_ids.shape
            flat_chars = char_ids.view(batch_size * seq_len, word_len)
            char_repr = self.char_emb(flat_chars).transpose(1, 2)
            pooled = [F.relu(conv(char_repr)).max(dim=-1).values for conv in self.char_convs]
            char_feats = torch.cat(pooled, dim=-1).view(batch_size, seq_len, self.char_out_dim)
            parts.append(char_feats)

        if self.use_lexical_features:
            if lexical_features is None or self.lexical_proj is None:
                raise ValueError(
                    "lexical_features must be provided when use_lexical_features=True."
                )
            parts.append(self.lexical_proj(lexical_features))

        combined = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if self.layer_norm is not None:
            combined = self.layer_norm(combined)
        return self.dropout(combined)
