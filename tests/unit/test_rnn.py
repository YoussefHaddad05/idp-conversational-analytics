"""Unit tests for the BiRNN-CRF tagger on the shared embedding, CRF, and trainer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from idp_analytics.config import load_yaml
from idp_analytics.data.bio_converter import load_labels_json
from idp_analytics.data.pytorch_dataset import (
    InvoiceSequenceDataset,
    Vocabulary,
    collate_sequence_batch,
)
from idp_analytics.models.neural.crf import LinearChainCRF
from idp_analytics.models.neural.rnn import BiRNNCRF
from idp_analytics.models.neural.trainer import NeuralSequenceTrainer
from tests.unit.synthetic_invoices import make_invoices

LABELS = load_labels_json()


def _dataset(n: int, seed: int) -> InvoiceSequenceDataset:
    tokens, tags = make_invoices(n, seed)
    label_ids = [[LABELS["label2id"][tag] for tag in doc] for doc in tags]
    return InvoiceSequenceDataset(tokens, label_ids, vocab=Vocabulary.from_tokens(tokens))


def _model(vocab: Vocabulary, **overrides: object) -> BiRNNCRF:
    torch.manual_seed(42)
    options = {
        "word_emb_dim": 16,
        "char_emb_dim": 8,
        "char_num_filters": 8,
        "hidden_dim": 24,
        "num_layers": 1,
        "dropout": 0.1,
        "use_lexical_features": True,
        "use_iob2_constraints": True,
        "id2label": LABELS["id2label"],
    }
    model = BiRNNCRF(
        vocab.num_words, vocab.num_chars, LABELS["num_labels"], **{**options, **overrides}
    )
    model.attach_artifacts(vocab, LABELS["label2id"], LABELS["id2label"])
    return model


@pytest.mark.unit
def test_uses_a_vanilla_rnn_and_the_shared_crf() -> None:
    vocab = _dataset(2, seed=1).vocab
    model = _model(vocab, num_layers=2)
    assert type(model.lstm) is torch.nn.RNN
    assert model.lstm.bidirectional and model.lstm.nonlinearity == "tanh"
    assert (model.lstm.num_layers, model.lstm.dropout) == (2, 0.1)
    assert type(model.crf) is LinearChainCRF
    assert not model.crf.allowed_transitions.all()  # Invalid BIO steps are blocked
    assert _model(vocab, use_crf=False).crf is None


@pytest.mark.unit
@pytest.mark.parametrize("use_crf", [False, True])
def test_padding_does_not_change_results(use_crf: bool) -> None:
    dataset = _dataset(2, seed=1)
    short, long = dataset[0], dataset[1]
    short = {
        key: value[:5] if isinstance(value, list) else value for key, value in short.items()
    } | {"length": 5}
    # The Char-CNN is off because its output shifts slightly with the longest word in a batch,
    # which is a property of the shared embedding, not of the RNN's handling of padding.
    model = _model(dataset.vocab, use_crf=use_crf, use_char_cnn=False).eval()

    alone, other = collate_sequence_batch([short]), collate_sequence_batch([long])
    together = collate_sequence_batch([short, long])
    lexical = {"tokens": together["tokens"]}
    emissions = model(together["word_ids"], together["char_ids"], together["lengths"], **lexical)
    expected = model(alone["word_ids"], alone["char_ids"], alone["lengths"], tokens=alone["tokens"])
    torch.testing.assert_close(emissions[0, :5], expected[0])
    assert model.decode(together) == model.decode(alone) + model.decode(other)


@pytest.mark.unit
@pytest.mark.parametrize("use_crf", [False, True])
def test_shared_trainer_learns_saves_and_reloads(use_crf: bool, tmp_path: Path) -> None:
    dataset = _dataset(16, seed=1)
    loader = DataLoader(dataset, batch_size=8, collate_fn=collate_sequence_batch)
    model = _model(dataset.vocab, use_crf=use_crf)
    trainer = NeuralSequenceTrainer(
        model=model,
        vocab=dataset.vocab,
        label2id=LABELS["label2id"],
        id2label=LABELS["id2label"],
        model_name=BiRNNCRF.MODEL_NAME,
        model_config=model.model_config(),
        lr=0.01,
        max_epochs=30,
        patience=30,
        device="cpu",
    )
    result = trainer.fit(loader, loader, loader, tmp_path / "ckpt", tmp_path / "metrics")
    assert result["test_metrics"]["model_name"] == "birnn_crf"
    assert result["test_metrics"]["micro_f1"] > 0.95
    assert (tmp_path / "metrics" / "birnn_crf_official.json").exists()

    # Both checkpoint formats, the trainer's and the model's own, restore the same model
    tokens = dataset.tokens_list
    saved = model.save(tmp_path / "own")
    assert torch.load(saved, weights_only=False)["model_name"] == "birnn_crf"
    for path in (result["checkpoint_path"], saved):
        restored = BiRNNCRF.load(path, device="cpu")
        assert type(restored.lstm) is torch.nn.RNN
        assert restored.predict(tokens, device="cpu") == model.predict(tokens, device="cpu")


@pytest.mark.unit
def test_yaml_matches_shared_wildreceipt_contract() -> None:
    rnn = load_yaml("configs/models/birnn_crf.yaml")
    lstm = load_yaml("configs/models/bilstm_crf.yaml")
    assert rnn["model"]["name"] == BiRNNCRF.MODEL_NAME
    assert lstm["model"]["name"] == "bilstm_crf"
    assert rnn["training"]["split_mode"] == lstm["training"]["split_mode"] == "official"
    assert set(rnn["model"].keys()) == set(lstm["model"].keys())
    assert set(rnn["training"].keys()) == set(lstm["training"].keys())
