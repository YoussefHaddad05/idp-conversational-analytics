"""Bidirectional vanilla (Elman) RNN tagger, the neural baseline of the benchmark.

    word + char + lexical embedding -> BiRNN (tanh) -> linear -> softmax (or optional CRF)

The recurrence h_t = tanh(W x_t + U h_{t-1} + b) has no gates, so gradients shrink over long
documents. That is the weakness the BiLSTM and BiGRU models are compared against.

Everything except the recurrent cell is inherited from `BiLSTMCRF`, so the comparison between
the two models is about the cell and the output layer, not about different surrounding code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF


class BiRNNTagger(BiLSTMCRF):
    """`BiLSTMCRF` with a vanilla `nn.RNN` cell and the CRF switched off by default."""

    MODEL_NAME = "rnn"

    def __init__(self, *args: Any, use_crf: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, use_crf=use_crf, **kwargs)
        # The parent's forward() runs whatever recurrent layer is stored in `self.lstm`.
        self.lstm = nn.RNN(
            input_size=self.lstm.input_size,
            hidden_size=self.lstm.hidden_size,
            num_layers=self.lstm.num_layers,
            nonlinearity="tanh",
            batch_first=True,
            bidirectional=True,
            dropout=self.lstm.dropout,
        )

    def save(self, output_dir: str | Path) -> Path:
        """Save like the parent, but record this model's own name in the checkpoint."""
        path = super().save(output_dir)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        checkpoint["model_name"] = self.MODEL_NAME
        torch.save(checkpoint, path)
        return path
