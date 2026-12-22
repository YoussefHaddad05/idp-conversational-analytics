"""Word-level BiGRU encoder with injected embeddings and CRF."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiGRUCRF(nn.Module):
    """Produce batch-first emissions and delegate sequence scoring to a CRF.

    embeddings(word_ids, char_ids) must return [batch, time, input_dim].
    crf must follow the pytorch-crf batch_first=True interface and implement
    any required BIO constraints during both scoring and decoding.
    Masks are boolean, with True for real tokens and False for right padding.
    """

    def __init__(
        self,
        embeddings: nn.Module,
        crf: nn.Module,
        input_dim: int,
        hidden_dim: int,
        num_labels: int,
        num_layers: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if not getattr(crf, "batch_first", True):
            raise ValueError("The CRF must use batch_first=True")
        if getattr(crf, "num_tags", num_labels) != num_labels:
            raise ValueError("CRF tag count must match num_labels")

        self.embeddings = embeddings
        self.crf = crf
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.projection = nn.Linear(2 * hidden_dim, num_labels)

    def forward(self, word_ids: Tensor, char_ids: Tensor, mask: Tensor) -> Tensor:
        """Map [B, T] words and [B, T, W] characters to [B, T, C] raw scores."""
        if mask.dtype != torch.bool or mask.ndim != 2 or mask.shape != word_ids.shape:
            raise ValueError("mask must be boolean and match word_ids [batch, time]")
        if char_ids.ndim != 3 or char_ids.shape[:2] != word_ids.shape:
            raise ValueError("char_ids must have shape [batch, time, word_length]")
        if not mask.numel() or not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Each sequence must be nonempty and right-padded")

        # Packing prevents the backward GRU from reading padded tokens.
        lengths = mask.sum(dim=1).cpu()
        features = self.dropout(self.embeddings(word_ids, char_ids))
        packed = pack_padded_sequence(features, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.gru(packed)
        states, _ = pad_packed_sequence(encoded, batch_first=True, total_length=mask.size(1))
        return self.projection(self.dropout(states))

    def compute_loss(self, emissions: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
        """Return mean negative log-likelihood per sequence using the forward mask."""
        # Some CRFs index even masked tags, so replace padding sentinels such as -100.
        tags = labels.masked_fill(~mask, 0)
        return -self.crf(emissions, tags, mask=mask, reduction="mean")

    @torch.no_grad()
    def decode(self, emissions: Tensor, mask: Tensor) -> list[list[int]]:
        """Return one Viterbi path per sequence, excluding padding."""
        return self.crf.decode(emissions, mask=mask)
