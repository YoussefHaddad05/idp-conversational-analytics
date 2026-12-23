"""Shared word + multi-kernel character CNN embedding module for neural NER models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class WordCharEmbedding(nn.Module):
    """Concatenated word embeddings and optional multi-kernel Char-CNN representations."""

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
    ) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=word_emb_dim,
            padding_idx=padding_idx,
        )
        self.use_char_cnn = bool(use_char_cnn and char_vocab_size > 0)
        self.dropout = nn.Dropout(dropout)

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
            self.output_dim = word_emb_dim + self.char_out_dim
        else:
            self.char_emb = None
            self.char_convs = nn.ModuleList()
            self.char_out_dim = 0
            self.output_dim = word_emb_dim

    def forward(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute token representations of shape `(batch, seq_len, output_dim)`."""
        word_repr = self.word_emb(word_ids)
        if not self.use_char_cnn:
            return self.dropout(word_repr)

        if char_ids is None:
            raise ValueError("char_ids must be provided when use_char_cnn=True.")

        batch_size, seq_len, word_len = char_ids.shape
        flat_chars = char_ids.view(batch_size * seq_len, word_len)
        # (B * L, char_emb_dim, W)
        char_repr = self.char_emb(flat_chars).transpose(1, 2)

        pooled = [F.relu(conv(char_repr)).max(dim=-1).values for conv in self.char_convs]
        char_feats = torch.cat(pooled, dim=-1).view(batch_size, seq_len, self.char_out_dim)
        combined = torch.cat([word_repr, char_feats], dim=-1)
        return self.dropout(combined)
