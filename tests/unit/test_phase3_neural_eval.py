"""Unit and end-to-end smoke tests for Phase 3 evaluation harness and BiLSTM-CRF."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from idp_analytics.config import resolve_path
from idp_analytics.data.pytorch_dataset import (
    InvoiceSequenceDataset,
    Vocabulary,
    collate_sequence_batch,
)
from idp_analytics.evaluation.metrics import (
    build_benchmark_summary,
    evaluate_bio_predictions,
    save_metrics_report,
)
from idp_analytics.models.base import count_parameters
from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF
from idp_analytics.models.neural.crf import LinearChainCRF


@pytest.mark.unit
def test_seqeval_metrics_strict_and_support_filtered(tmp_path: Path) -> None:
    # Doc 1: exact match on TOTAL & INVOICE_DATE
    # Doc 2: partial span error on TOTAL -> strict mode penalizes both P and R (0/1 for Doc 2's TOTAL)
    # SELLER_SITE has 0 ground-truth support
    true_tags = [
        ["O", "B-TOTAL", "I-TOTAL", "B-INVOICE_DATE"],
        ["B-TOTAL", "I-TOTAL", "O"],
    ]
    pred_tags = [
        ["O", "B-TOTAL", "I-TOTAL", "B-INVOICE_DATE"],
        ["B-TOTAL", "O", "O"],
    ]

    report = evaluate_bio_predictions(
        true_tags,
        pred_tags,
        model_name="dummy_model",
        split_name="test",
        split_mode="inter",
        latencies_ms=[1.5, 2.5],
        param_count=1234,
        checkpoint_size_mb=0.5,
        entity_types=["TOTAL", "INVOICE_DATE", "SELLER_SITE"],
    )

    assert report["zero_support_entities"] == ["SELLER_SITE"]
    assert report["exact_match_doc_accuracy"] == pytest.approx(0.5)
    assert report["per_entity"]["INVOICE_DATE"]["f1"] == pytest.approx(1.0)
    # TOTAL: 1 TP (doc 1), 1 FP (doc 2), 1 FN (doc 2) -> P=0.5, R=0.5, F1=0.5
    assert report["per_entity"]["TOTAL"]["f1"] == pytest.approx(0.5)
    assert report["per_entity"]["SELLER_SITE"]["support"] == 0

    # support_filtered_macro_f1 averages only TOTAL (0.5) and INVOICE_DATE (1.0) -> 0.75
    assert report["support_filtered_macro_f1"] == pytest.approx(0.75)
    # macro_f1 includes SELLER_SITE (0.0) -> (0.5 + 1.0 + 0.0) / 3 = 0.5
    assert report["macro_f1"] == pytest.approx(0.5)
    assert report["avg_latency_ms"] == pytest.approx(2.0)

    metrics_dir = tmp_path / "metrics"
    save_metrics_report(report, metrics_dir / "dummy_model_inter.json")
    df = build_benchmark_summary(
        metrics_dir=metrics_dir,
        out_csv=tmp_path / "benchmark_summary.csv",
        out_json=tmp_path / "benchmark_summary.json",
    )
    assert len(df) == 1
    assert df.loc[0, "model_name"] == "dummy_model"
    assert (tmp_path / "benchmark_summary.csv").exists()
    assert (tmp_path / "benchmark_summary.json").exists()


@pytest.mark.unit
def test_linear_chain_crf_matches_brute_force_and_handles_padding() -> None:
    torch.manual_seed(42)
    B, T, C = 2, 4, 3
    crf = LinearChainCRF(num_tags=C)
    emissions = torch.randn(B, T, C, dtype=torch.float64)
    crf.double()

    # Unequal sequence lengths: seq 0 has len=4, seq 1 has len=2 with -100 padded tags
    lengths = [4, 2]
    tags = torch.tensor(
        [
            [0, 1, 2, 1],
            [2, 0, -100, -100],
        ],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [
            [True, True, True, True],
            [True, True, False, False],
        ],
        dtype=torch.bool,
    )

    nll = crf.neg_log_likelihood(emissions, tags, mask=mask, reduction="none")
    decoded = crf.decode(emissions, mask=mask)

    for b in range(B):
        seq_len = lengths[b]
        all_scores = []
        best_path = None
        best_score = -float("inf")
        for path in itertools.product(range(C), repeat=seq_len):
            s = crf.start_transitions[path[0]] + emissions[b, 0, path[0]]
            for t in range(1, seq_len):
                s = s + crf.transitions[path[t - 1], path[t]] + emissions[b, t, path[t]]
            s = s + crf.end_transitions[path[-1]]
            all_scores.append(s)
            if float(s.item()) > best_score:
                best_score = float(s.item())
                best_path = list(path)

        log_z = torch.logsumexp(torch.stack(all_scores), dim=0)
        gold_path = tags[b, :seq_len].tolist()
        gold_score = crf.start_transitions[gold_path[0]] + emissions[b, 0, gold_path[0]]
        for t in range(1, seq_len):
            gold_score = (
                gold_score
                + crf.transitions[gold_path[t - 1], gold_path[t]]
                + emissions[b, t, gold_path[t]]
            )
        gold_score = gold_score + crf.end_transitions[gold_path[-1]]
        expected_nll = log_z - gold_score

        assert float(nll[b].item()) == pytest.approx(float(expected_nll.item()), abs=1e-5)
        assert decoded[b] == best_path


@pytest.mark.unit
def test_bilstm_crf_forward_backward_decode_and_ce_ablation() -> None:
    tokens_list = [
        ["TOTAL", "828.69", "EUR", "a"],
        ["Date", "23-Jan-2002"],
    ]
    label_ids_list = [
        [3, 4, 4, 0],
        [7, 8],
    ]
    vocab = Vocabulary.from_tokens(tokens_list, min_freq=1)
    ds = InvoiceSequenceDataset(tokens_list, label_ids_list, vocab=vocab)
    batch = collate_sequence_batch([ds[0], ds[1]])

    model = BiLSTMCRF(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=21,
        word_emb_dim=16,
        char_emb_dim=8,
        char_num_filters=8,
        char_kernel_sizes=(3, 4, 5),
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
        use_crf=True,
    )
    assert count_parameters(model) > 0

    loss = model.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()

    assert model.embedding.word_emb.weight.grad is not None
    assert model.embedding.word_emb.weight.grad.abs().sum().item() > 0
    assert model.embedding.char_convs[0].weight.grad is not None
    assert model.embedding.char_convs[0].weight.grad.abs().sum().item() > 0
    assert model.lstm.weight_ih_l0.grad is not None
    assert model.lstm.weight_ih_l0.grad.abs().sum().item() > 0
    assert model.crf is not None
    assert model.crf.transitions.grad is not None
    assert model.crf.transitions.grad.abs().sum().item() > 0

    decoded = model.decode(batch)
    assert [len(seq) for seq in decoded] == batch["lengths"].tolist()

    # Cross-entropy ablation toggle
    ce_model = BiLSTMCRF(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=21,
        word_emb_dim=16,
        char_emb_dim=8,
        char_num_filters=8,
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        use_crf=False,
    )
    ce_loss = ce_model.compute_loss(batch)
    assert torch.isfinite(ce_loss)
    ce_decoded = ce_model.decode(batch)
    assert [len(seq) for seq in ce_decoded] == batch["lengths"].tolist()


@pytest.mark.unit
def test_bilstm_crf_class_weights_save_and_reload(tmp_path: Path) -> None:
    vocab = Vocabulary.from_tokens([["TOTAL", "828.69", "EUR"]], min_freq=1)
    weights = torch.ones(21, dtype=torch.float32) * 2.5
    model = BiLSTMCRF(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=21,
        word_emb_dim=16,
        char_emb_dim=8,
        char_num_filters=8,
        char_kernel_sizes=(3,),
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        use_crf=False,
        class_weights=weights,
    )
    id2label = {str(i): "O" if i == 0 else f"B-ENT_{i}" for i in range(21)}
    label2id = {v: int(k) for k, v in id2label.items()}
    model.attach_artifacts(vocab=vocab, label2id=label2id, id2label=id2label)

    ckpt_path = model.save(tmp_path / "weighted_bilstm")
    loaded = BiLSTMCRF.load(ckpt_path, device="cpu")
    assert loaded.class_weights is not None
    assert torch.allclose(loaded.class_weights, weights)
    preds = loaded.predict([["TOTAL", "828.69", "EUR"]])
    assert len(preds) == 1 and len(preds[0]) == 3


@pytest.mark.unit
def test_train_cli_bilstm_crf_smoke_test(tmp_path: Path) -> None:
    if not resolve_path("data/processed/train.parquet").exists():
        pytest.skip("Processed Parquets not found locally; skipping end-to-end smoke test.")

    ckpt_dir = tmp_path / "checkpoints"
    metrics_dir = tmp_path / "reports" / "metrics"
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--model",
        "bilstm_crf",
        "--config",
        "configs/models/bilstm_crf.yaml",
        "--split",
        "inter",
        "--output-dir",
        str(ckpt_dir),
        "--metrics-dir",
        str(metrics_dir),
        "--smoke-test",
        "--max-epochs",
        "2",
        "--device",
        "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Smoke test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    ckpt_path = ckpt_dir / "bilstm_crf" / "best_model.pt"
    metrics_path = metrics_dir / "bilstm_crf_inter.json"
    summary_csv = metrics_dir.parent / "benchmark_summary.csv"
    assert ckpt_path.exists()
    assert metrics_path.exists()
    assert summary_csv.exists()

    with metrics_path.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    assert metrics["model_name"] == "bilstm_crf"
    assert metrics["split_mode"] == "inter"
    assert metrics["num_docs"] == 32
    assert metrics["param_count"] > 0
    assert metrics["avg_latency_ms"] is not None

    loaded = BiLSTMCRF.load(ckpt_path, device="cpu")
    preds = loaded.predict([["TOTAL", "828.69", "EUR"]])
    assert len(preds) == 1
    assert len(preds[0]) == 3
