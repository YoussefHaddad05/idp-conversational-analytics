"""Unit and end-to-end smoke tests for Phase 3 evaluation harness and BiLSTM-CRF."""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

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
from idp_analytics.models.neural.augmentation import SpanShuffleDataset, permute_bio_chunks
from idp_analytics.models.neural.bigru_crf import BiGRUCRF
from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF
from idp_analytics.models.neural.crf import LinearChainCRF, build_iob2_constraint_masks
from idp_analytics.models.neural.embeddings import (
    LockedDropout,
    WordCharEmbedding,
    extract_lexical_features,
)
from idp_analytics.models.neural.trainer import (
    ModelEMA,
    NeuralSequenceTrainer,
    build_rare_entity_sample_weights,
    compute_balanced_class_weights,
)


@pytest.mark.unit
def test_seqeval_metrics_strict_and_support_filtered(tmp_path: Path) -> None:
    # Doc 1: exact match on TOTAL & DATE
    # Doc 2: partial span error on TOTAL -> strict mode penalizes both P and R (0/1 for Doc 2's TOTAL)
    # TIPS has 0 ground-truth support
    true_tags = [
        ["O", "B-TOTAL", "I-TOTAL", "B-DATE"],
        ["B-TOTAL", "I-TOTAL", "O"],
    ]
    pred_tags = [
        ["O", "B-TOTAL", "I-TOTAL", "B-DATE"],
        ["B-TOTAL", "O", "O"],
    ]

    report = evaluate_bio_predictions(
        true_tags,
        pred_tags,
        model_name="dummy_model",
        split_name="test",
        split_mode="official",
        latencies_ms=[1.5, 2.5],
        param_count=1234,
        checkpoint_size_mb=0.5,
        entity_types=["TOTAL", "DATE", "TIPS"],
    )

    assert report["zero_support_entities"] == ["TIPS"]
    assert report["exact_match_doc_accuracy"] == pytest.approx(0.5)
    assert report["per_entity"]["DATE"]["f1"] == pytest.approx(1.0)
    # TOTAL: 1 TP (doc 1), 1 FP (doc 2), 1 FN (doc 2) -> P=0.5, R=0.5, F1=0.5
    assert report["per_entity"]["TOTAL"]["f1"] == pytest.approx(0.5)
    assert report["per_entity"]["TIPS"]["support"] == 0

    # support_filtered_macro_f1 averages only TOTAL (0.5) and DATE (1.0) -> 0.75
    assert report["support_filtered_macro_f1"] == pytest.approx(0.75)
    # macro_f1 includes TIPS (0.0) -> (0.5 + 1.0 + 0.0) / 3 = 0.5
    assert report["macro_f1"] == pytest.approx(0.5)
    assert report["avg_latency_ms"] == pytest.approx(2.0)

    metrics_dir = tmp_path / "metrics"
    save_metrics_report(report, metrics_dir / "dummy_model_official.json")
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
        num_labels=25,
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
        num_labels=25,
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
    weights = torch.ones(25, dtype=torch.float32) * 2.5
    model = BiLSTMCRF(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=25,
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
    id2label = {str(i): "O" if i == 0 else f"B-ENT_{i}" for i in range(25)}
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
        "official",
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
    metrics_path = metrics_dir / "bilstm_crf_official.json"
    summary_csv = metrics_dir.parent / "benchmark_summary.csv"
    assert ckpt_path.exists()
    assert metrics_path.exists()
    assert summary_csv.exists()

    with metrics_path.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    assert metrics["model_name"] == "bilstm_crf"
    assert metrics["split_mode"] == "official"
    assert metrics["num_docs"] == 32
    assert metrics["param_count"] > 0
    assert metrics["avg_latency_ms"] is not None

    loaded = BiLSTMCRF.load(ckpt_path, device="cpu")
    preds = loaded.predict([["TOTAL", "828.69", "EUR"]])
    assert len(preds) == 1
    assert len(preds[0]) == 3


@pytest.mark.unit
def test_crf_iob2_constraints_block_illegal_transitions() -> None:
    id2label = {
        0: "O",
        1: "B-PROD_ITEM",
        2: "I-PROD_ITEM",
        3: "B-SUBTOTAL",
        4: "I-SUBTOTAL",
        5: "B-TOTAL",
        6: "I-TOTAL",
    }
    allowed_start, allowed_trans = build_iob2_constraint_masks(id2label)
    assert allowed_start.tolist() == [True, True, False, True, False, True, False]
    assert not allowed_trans[0, 6].item()  # O -> I-TOTAL blocked
    assert not allowed_trans[1, 4].item()  # B-PROD_ITEM -> I-SUBTOTAL blocked
    assert allowed_trans[1, 1].item()  # B-PROD_ITEM -> B-PROD_ITEM allowed
    assert allowed_trans[1, 2].item()  # B-PROD_ITEM -> I-PROD_ITEM allowed

    crf = LinearChainCRF(num_tags=7, id2label=id2label)
    with torch.no_grad():
        crf.start_transitions.zero_()
        crf.end_transitions.zero_()
        crf.transitions.zero_()

    # Case 1: O -> I-TOTAL strongly favored by emissions, must still be blocked
    # Case 2: B-PROD_ITEM -> I-SUBTOTAL strongly favored by emissions, must still be blocked
    # Case 3: START -> I-TOTAL strongly favored at t=0, must still be blocked
    emissions = torch.full((3, 2, 7), -10.0)
    emissions[0, 0, 0] = 5.0
    emissions[0, 1, 6] = 10.0
    emissions[0, 1, 5] = 1.0
    emissions[1, 0, 1] = 5.0
    emissions[1, 1, 4] = 10.0
    emissions[1, 1, 2] = 1.0
    emissions[2, 0, 6] = 10.0
    emissions[2, 0, 5] = 1.0
    emissions[2, 1, 0] = 5.0

    decoded = crf.decode(emissions)
    assert decoded[0] != [0, 6]
    assert not id2label[decoded[0][1]].startswith("I-") or decoded[0][0] == 5
    assert decoded[1] != [1, 4]
    assert decoded[1] == [1, 2]
    assert not id2label[decoded[2][0]].startswith("I-")


@pytest.mark.unit
def test_word_dropout_and_lexical_features() -> None:
    feats = extract_lexical_features(
        [["INV/30-14/832", "Mclean-Cochran", "$100.00"]],
        max_len=4,
        device=torch.device("cpu"),
    )
    assert feats.shape == (1, 4, 16)
    # Padding position 3 must be all zeros
    assert torch.all(feats[0, 3] == 0.0)

    # 'INV/30-14/832': has_digit=1 (idx 6), has_slash=1 (idx 9), all_alpha=0 (idx 4)
    assert feats[0, 0, 4].item() == 0.0
    assert feats[0, 0, 6].item() == 1.0
    assert feats[0, 0, 9].item() == 1.0

    # 'Mclean-Cochran': is_title=1 (idx 1), has_digit=0 (idx 6), has_hyphen=1 (idx 8), has_slash=0 (idx 9)
    assert feats[0, 1, 1].item() == 1.0
    assert feats[0, 1, 6].item() == 0.0
    assert feats[0, 1, 8].item() == 1.0
    assert feats[0, 1, 9].item() == 0.0

    # '$100.00': is_currency=1 (idx 13), has_dot_or_colon=1 (idx 12)
    assert feats[0, 2, 12].item() == 1.0
    assert feats[0, 2, 13].item() == 1.0

    # Word dropout test: deterministic in eval(), replaces non-PAD with UNK in train()
    torch.manual_seed(42)
    emb = WordCharEmbedding(
        vocab_size=10,
        word_emb_dim=8,
        use_char_cnn=False,
        dropout=0.0,
        word_dropout=0.99,
        padding_idx=0,
    )
    word_ids = torch.tensor([[2, 3, 0]], dtype=torch.long)

    emb.eval()
    out_eval_1 = emb(word_ids)
    out_eval_2 = emb(word_ids)
    assert torch.allclose(out_eval_1, out_eval_2)
    assert torch.allclose(out_eval_1[0, 0], emb.word_emb.weight[2])

    emb.train()
    out_train = emb(word_ids)
    # Non-PAD words (prob 0.99) drop to UNK_ID (1); PAD (0) remains PAD embedding
    assert torch.allclose(out_train[0, 2], emb.word_emb.weight[0])
    assert torch.allclose(out_train[0, 0], emb.word_emb.weight[Vocabulary.UNK_ID])


@pytest.mark.unit
def test_bilstm_crf_v2_roundtrip_and_backcompat(tmp_path: Path) -> None:
    tokens_list = [["TOTAL", "08/14/2019", "SAFEWAY"]]
    label_ids_list = [[0, 7, 1]]
    vocab = Vocabulary.from_tokens(tokens_list, min_freq=1)
    ds = InvoiceSequenceDataset(tokens_list, label_ids_list, vocab=vocab)
    batch = collate_sequence_batch([ds[0]])

    id2label = {
        "0": "O",
        "1": "B-STORE_NAME",
        "2": "I-STORE_NAME",
        "7": "B-DATE",
        "8": "I-DATE",
    }
    full_id2label = {
        str(i): id2label.get(str(i), f"B-ENT_{i}") for i in range(25)
    }
    full_label2id = {v: int(k) for k, v in full_id2label.items()}

    model = BiLSTMCRF(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=25,
        word_emb_dim=16,
        char_emb_dim=8,
        char_num_filters=8,
        char_kernel_sizes=(2, 3),
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        word_dropout=0.2,
        use_lexical_features=True,
        lexical_proj_dim=16,
        use_crf=True,
        use_iob2_constraints=True,
        id2label=full_id2label,
    )
    model.attach_artifacts(vocab=vocab, label2id=full_label2id, id2label=full_id2label)

    loss = model.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embedding.lexical_proj is not None
    assert model.embedding.lexical_proj[0].weight.grad is not None
    assert model.embedding.lexical_proj[0].weight.grad.abs().sum().item() > 0

    ckpt_path = model.save(tmp_path / "v2_bilstm")
    loaded = BiLSTMCRF.load(ckpt_path, device="cpu")
    assert loaded.use_lexical_features is True
    assert loaded.use_iob2_constraints is True
    assert loaded.crf is not None
    assert torch.equal(loaded.crf.allowed_transitions, model.crf.allowed_transitions)
    preds = loaded.predict(tokens_list)
    assert len(preds) == 1 and len(preds[0]) == 3

    # Verify committed WildReceipt checkpoint reloads and applies lowercase_words cleanly
    ckpt_artifact = resolve_path("artifacts/checkpoints/bilstm_crf_best_model.pt")
    if ckpt_artifact.exists():
        real_loaded = BiLSTMCRF.load(ckpt_artifact, device="cpu")
        assert real_loaded.num_labels == 25
        assert real_loaded._vocab is not None and real_loaded._vocab.lowercase_words is True
        real_preds = real_loaded.predict([["TOTAL", "$18.45"]])
        assert len(real_preds) == 1 and len(real_preds[0]) == 2
        assert real_preds[0][0] == "O" and real_preds[0][1] == "B-TOTAL"


@pytest.mark.unit
def test_permute_bio_chunks_and_span_shuffle_dataset() -> None:
    id2label = {
        "0": "O",
        "1": "B-TOTAL",
        "2": "I-TOTAL",
        "3": "B-STORE_NAME",
        "4": "I-STORE_NAME",
    }
    tokens = ["RECEIPT", "Trader", "Joes", "Note", "TOTAL", "100", "USD"]
    label_ids = [0, 3, 4, 0, 1, 2, 2]
    word_ids = [10, 11, 12, 13, 14, 15, 16]
    char_ids = [[i] for i in range(len(tokens))]

    seen_orders = set()
    for seed in range(20):
        rng = random.Random(seed)
        w, c, y, t = permute_bio_chunks(word_ids, char_ids, label_ids, tokens, id2label, rng)
        seen_orders.add(tuple(t))
        assert len(w) == len(c) == len(y) == len(t) == len(tokens)
        assert Counter(t) == Counter(tokens)
        assert Counter(y) == Counter(label_ids)

        # Verify valid IOB2 and intact spans
        tags = [id2label[str(idx)] for idx in y]
        for idx, tag in enumerate(tags):
            if tag.startswith("I-"):
                ent = tag[2:]
                assert idx > 0 and tags[idx - 1] in {f"B-{ent}", f"I-{ent}"}
        # 'Trader Joes' and 'TOTAL 100 USD' must remain contiguous in exact order
        joined = " ".join(t)
        assert "Trader Joes" in joined
        assert "TOTAL 100 USD" in joined

    assert len(seen_orders) > 1

    vocab = Vocabulary.from_tokens([tokens], min_freq=1)
    base_ds = InvoiceSequenceDataset([tokens], [label_ids], vocab=vocab)
    aug_ds = SpanShuffleDataset(base_ds, id2label=id2label, shuffle_prob=1.0, seed=42)
    sample = aug_ds[0]
    assert sample["length"] == len(tokens)
    assert "Trader Joes" in " ".join(sample["tokens"])


@pytest.mark.unit
def test_locked_dropout_timestep_consistency_and_eval_identity() -> None:
    torch.manual_seed(42)
    drop = LockedDropout(p=0.5)
    x = torch.ones((2, 5, 16), dtype=torch.float32)

    drop.train()
    y_train = drop(x)
    # Every timestep t must have the exact same zero/non-zero channel mask for each batch item
    zero_mask_t0 = y_train[:, 0, :] == 0
    for t in range(1, 5):
        assert torch.equal(y_train[:, t, :] == 0, zero_mask_t0)
    assert (zero_mask_t0.any()) and ((~zero_mask_t0).any())

    drop.eval()
    y_eval = drop(x)
    assert torch.equal(y_eval, x)


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [BiLSTMCRF, BiGRUCRF])
def test_joint_crf_aux_ce_with_layer_norm_and_locked_dropout(tmp_path: Path, model_cls) -> None:
    tokens_list = [["TOTAL", "$28.69", "USD", "RECEIPT"]]
    label_ids_list = [[0, 23, 24, 24]]
    vocab = Vocabulary.from_tokens(tokens_list, min_freq=1)
    ds = InvoiceSequenceDataset(tokens_list, label_ids_list, vocab=vocab)
    batch = collate_sequence_batch([ds[0]])

    id2label = {str(i): "O" if i == 0 else ("B-TOTAL" if i == 23 else ("I-TOTAL" if i == 24 else f"B-E{i}")) for i in range(25)}
    label2id = {v: int(k) for k, v in id2label.items()}
    weights = torch.ones(25, dtype=torch.float32) * 1.5

    model = model_cls(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=25,
        word_emb_dim=16,
        char_emb_dim=8,
        char_num_filters=8,
        char_kernel_sizes=(2, 3),
        hidden_dim=16,
        num_layers=1,
        dropout=0.2,
        word_dropout=0.1,
        use_lexical_features=True,
        lexical_proj_dim=16,
        use_crf=True,
        use_iob2_constraints=True,
        use_layer_norm=True,
        use_locked_dropout=True,
        aux_ce_weight=0.35,
        aux_ce_label_smoothing=0.05,
        id2label=id2label,
        class_weights=weights,
    )
    model.attach_artifacts(vocab=vocab, label2id=label2id, id2label=id2label)

    loss = model.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    encoder_name = "gru" if model_cls is BiGRUCRF else "lstm"
    encoder = model.get_submodule(encoder_name)
    assert isinstance(encoder, torch.nn.GRU if model_cls is BiGRUCRF else torch.nn.LSTM)
    assert encoder.bidirectional and encoder.weight_ih_l0_reverse.grad is not None
    assert model.get_submodule(f"{encoder_name}_layer_norm").weight.grad is not None
    assert model.embedding.layer_norm is not None
    assert model.embedding.layer_norm.weight.grad is not None

    ckpt_path = model.save(tmp_path / f"bi{encoder_name}_crf")
    loaded = model_cls.load(ckpt_path, device="cpu")
    assert loaded.use_layer_norm is True
    assert loaded.use_locked_dropout is True
    assert loaded.aux_ce_weight == pytest.approx(0.35)
    assert loaded.aux_ce_label_smoothing == pytest.approx(0.05)
    assert loaded.class_weights is not None and torch.allclose(loaded.class_weights, weights)
    preds = loaded.predict(tokens_list)
    assert len(preds) == 1 and len(preds[0]) == 4


@pytest.mark.unit
def test_ema_balanced_weights_rare_sampler_cosine_and_min_epochs(tmp_path: Path) -> None:
    id2label = {"0": "O", "1": "B-COMMON", "2": "B-RARE"}
    label2id = {v: int(k) for k, v in id2label.items()}
    # 5 docs with COMMON, 1 doc with RARE
    train_labels = [
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
        [0, 2, 0],
    ]
    cw = compute_balanced_class_weights(train_labels, num_labels=3, min_w=0.5, max_w=4.0)
    assert cw.shape == (3,)
    assert torch.isfinite(cw).all()
    assert cw[2] > cw[1] > cw[0]
    assert cw[0] >= 0.5 and cw[2] <= 4.0

    sw = build_rare_entity_sample_weights(train_labels, id2label=id2label, max_weight=4.0)
    assert len(sw) == 6
    assert sw[5] > sw[0] and sw[5] <= 4.0

    tokens_list = [["a", "b", "c"]] * 6
    vocab = Vocabulary.from_tokens(tokens_list, min_freq=1)
    ds = InvoiceSequenceDataset(tokens_list, train_labels, vocab=vocab)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_sequence_batch)

    model = BiLSTMCRF(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=3,
        word_emb_dim=8,
        char_emb_dim=4,
        char_num_filters=4,
        char_kernel_sizes=(2,),
        hidden_dim=8,
        num_layers=1,
        dropout=0.1,
        use_crf=True,
        use_iob2_constraints=True,
        id2label=id2label,
    )
    ema = ModelEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    with ema.apply_to(model):
        for name, p in model.named_parameters():
            if name in ema.shadow:
                assert torch.allclose(p, ema.shadow[name])

    trainer = NeuralSequenceTrainer(
        model=model,
        vocab=vocab,
        label2id=label2id,
        id2label=id2label,
        model_name="bilstm_crf",
        model_config=model.model_config(),
        lr=1e-3,
        crf_weight_decay=0.05,
        max_epochs=4,
        min_epochs=3,
        patience=1,
        scheduler_type="cosine",
        warmup_ratio=0.25,
        min_lr_ratio=0.01,
        ema_decay=0.99,
        device="cpu",
        use_amp=False,
    )
    res = trainer.fit(
        train_loader=loader,
        val_loader=loader,
        test_loader=None,
        checkpoint_dir=tmp_path / "ckpts",
        metrics_dir=tmp_path / "metrics",
    )
    # Even with patience=1, min_epochs=3 prevents stopping before epoch 3
    assert len(res["history"]) >= 3
    assert "val_greedy_micro_f1" in res["history"][0]
