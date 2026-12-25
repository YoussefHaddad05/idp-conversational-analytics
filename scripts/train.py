"""Unified CLI entrypoint for training and evaluating sequence-labeling models.

Usage:
    python scripts/train.py --model bilstm_crf --config configs/models/bilstm_crf.yaml --split official
    python scripts/train.py --model bigru_crf --smoke-test --max-epochs 2
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from idp_analytics.config import load_base_config, load_dataset_config, load_yaml
from idp_analytics.data import (
    InvoiceSequenceDataset,
    LayoutLMv3RawDataset,
    Vocabulary,
    collate_sequence_batch,
    compute_class_weights,
    load_labels_json,
    load_text_split,
)
from idp_analytics.evaluation.metrics import (
    build_benchmark_summary,
    evaluate_bio_predictions,
    save_metrics_report,
)
from idp_analytics.models.hmm.model import HMMConfig, HMMTagger
from idp_analytics.models.neural.augmentation import SpanShuffleDataset
from idp_analytics.models.neural.bigru_crf import BiGRUCRF
from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF
from idp_analytics.models.neural.rnn import BiRNNCRF
from idp_analytics.models.neural.trainer import (
    NeuralSequenceTrainer,
    build_rare_entity_sample_weights,
    compute_balanced_class_weights,
    set_seed,
)
from idp_analytics.models.transformers.layoutlmv3 import LayoutLMv3Tagger

logger = logging.getLogger(__name__)


def _build_neural_loaders(
    split_mode: str,
    min_word_freq: int,
    lowercase_words: bool,
    max_word_len: int,
    batch_size: int,
    num_workers: int,
    smoke_test: bool,
    *,
    span_shuffle_prob: float = 0.0,
    balance_rare_entities: bool = False,
    rare_entity_max_weight: float = 4.0,
    seed: int = 42,
) -> tuple[Vocabulary, DataLoader[Any], DataLoader[Any], DataLoader[Any], dict[str, Any], list[list[int]]]:
    ds_cfg = load_dataset_config()
    labels_cfg = load_labels_json(ds_cfg.outputs.labels_path)

    tr_ids, tr_toks, _, _, tr_labels = load_text_split("train", split_mode=split_mode, dataset_config=ds_cfg)
    va_ids, va_toks, _, _, va_labels = load_text_split("val", split_mode=split_mode, dataset_config=ds_cfg)
    te_ids, te_toks, _, _, te_labels = load_text_split("test", split_mode=split_mode, dataset_config=ds_cfg)

    if smoke_test:
        tr_ids, tr_toks, tr_labels = tr_ids[:64], tr_toks[:64], tr_labels[:64]
        va_ids, va_toks, va_labels = va_ids[:32], va_toks[:32], va_labels[:32]
        te_ids, te_toks, te_labels = te_ids[:32], te_toks[:32], te_labels[:32]
        num_workers = 0

    # Fit vocabulary strictly on training tokens (zero leakage)
    vocab = Vocabulary.from_tokens(
        tr_toks,
        min_freq=min_word_freq,
        lowercase_words=lowercase_words,
    )

    base_train_ds = InvoiceSequenceDataset(
        tr_toks, tr_labels, vocab=vocab, sample_ids=tr_ids, max_word_len=max_word_len
    )
    train_ds: Dataset[dict[str, Any]] = (
        SpanShuffleDataset(
            base_train_ds,
            id2label=labels_cfg["id2label"],
            shuffle_prob=span_shuffle_prob,
            seed=seed,
        )
        if span_shuffle_prob > 0.0
        else base_train_ds
    )
    val_ds = InvoiceSequenceDataset(
        va_toks, va_labels, vocab=vocab, sample_ids=va_ids, max_word_len=max_word_len
    )
    test_ds = InvoiceSequenceDataset(
        te_toks, te_labels, vocab=vocab, sample_ids=te_ids, max_word_len=max_word_len
    )

    train_sampler = None
    train_shuffle = True
    if balance_rare_entities:
        sample_weights = build_rare_entity_sample_weights(
            tr_labels,
            id2label=labels_cfg["id2label"],
            max_weight=rare_entity_max_weight,
        )
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_sequence_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_sequence_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_sequence_batch,
    )
    return vocab, train_loader, val_loader, test_loader, labels_cfg, tr_labels


def train_recurrent_crf(
    model_cls: type[BiLSTMCRF] | type[BiGRUCRF],
    cfg: dict[str, Any],
    *,
    split_mode: str,
    output_dir: Path,
    metrics_dir: Path,
    max_epochs: int | None,
    batch_size: int | None,
    smoke_test: bool,
    device: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Train and evaluate a recurrent CRF using NeuralSequenceTrainer."""
    base_cfg = load_base_config()
    ds_cfg = load_dataset_config()
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    seed = int(t_cfg.get("seed", base_cfg.project.seed))
    set_seed(seed)

    eff_batch_size = batch_size or int(t_cfg.get("batch_size", 32))
    eff_epochs = max_epochs or int(t_cfg.get("max_epochs", 25))
    if smoke_test and max_epochs is None:
        eff_epochs = 2

    vocab, train_loader, val_loader, test_loader, labels_cfg, tr_labels = _build_neural_loaders(
        split_mode=split_mode,
        min_word_freq=int(t_cfg.get("min_word_freq", 2)),
        lowercase_words=bool(t_cfg.get("lowercase_words", False)),
        max_word_len=int(t_cfg.get("max_word_len", 32)),
        batch_size=eff_batch_size,
        num_workers=0 if smoke_test else int(base_cfg.runtime.num_workers),
        smoke_test=smoke_test,
        span_shuffle_prob=float(t_cfg.get("span_shuffle_prob", 0.0)),
        balance_rare_entities=bool(t_cfg.get("balance_rare_entities", False)),
        rare_entity_max_weight=float(t_cfg.get("rare_entity_max_weight", 4.0)),
        seed=seed,
    )

    class_weights = None
    if bool(t_cfg.get("use_balanced_class_weights", False)):
        class_weights = compute_balanced_class_weights(
            tr_labels,
            num_labels=int(labels_cfg["num_labels"]),
            min_w=float(t_cfg.get("min_class_weight", 0.5)),
            max_w=float(t_cfg.get("max_class_weight", 4.0)),
        )
    elif bool(t_cfg.get("use_class_weights", False)):
        class_weights = compute_class_weights(
            train_parquet_path=ds_cfg.outputs.processed_train,
            num_labels=int(labels_cfg["num_labels"]),
            max_weight=float(t_cfg.get("max_class_weight", 10.0)),
        )

    model = model_cls(
        vocab_size=vocab.num_words,
        char_vocab_size=vocab.num_chars,
        num_labels=int(labels_cfg["num_labels"]),
        word_emb_dim=int(m_cfg.get("word_emb_dim", 128)),
        char_emb_dim=int(m_cfg.get("char_emb_dim", 32)),
        char_num_filters=int(m_cfg.get("char_num_filters", 64)),
        char_kernel_sizes=m_cfg.get("char_kernel_sizes", [3, 4, 5]),
        use_char_cnn=bool(m_cfg.get("use_char_cnn", True)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        num_layers=int(m_cfg.get("num_layers", 2)),
        dropout=float(m_cfg.get("dropout", 0.3)),
        word_dropout=float(m_cfg.get("word_dropout", 0.0)),
        use_lexical_features=bool(m_cfg.get("use_lexical_features", False)),
        lexical_proj_dim=int(m_cfg.get("lexical_proj_dim", 32)),
        use_crf=bool(m_cfg.get("use_crf", True)),
        use_iob2_constraints=bool(m_cfg.get("use_iob2_constraints", False)),
        use_layer_norm=bool(m_cfg.get("use_layer_norm", False)),
        use_locked_dropout=bool(m_cfg.get("use_locked_dropout", False)),
        aux_ce_weight=float(m_cfg.get("aux_ce_weight", 0.0)),
        aux_ce_label_smoothing=float(m_cfg.get("aux_ce_label_smoothing", 0.0)),
        id2label=labels_cfg["id2label"],
        class_weights=class_weights,
    )
    model.attach_artifacts(
        vocab=vocab,
        label2id=labels_cfg["label2id"],
        id2label=labels_cfg["id2label"],
    )

    resolved_name = model_name or (
        "bigru_crf"
        if model_cls is BiGRUCRF
        else ("birnn_crf" if model_cls is BiRNNCRF else "bilstm_crf")
    )
    trainer = NeuralSequenceTrainer(
        model=model,
        vocab=vocab,
        label2id=labels_cfg["label2id"],
        id2label=labels_cfg["id2label"],
        model_name=resolved_name,
        model_config=model.model_config(),
        split_mode=split_mode,
        lr=float(t_cfg.get("lr", 1e-3)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
        crf_weight_decay=float(t_cfg.get("crf_weight_decay", 0.0)),
        max_grad_norm=float(t_cfg.get("max_grad_norm", 5.0)),
        max_epochs=eff_epochs,
        min_epochs=1 if smoke_test else int(t_cfg.get("min_epochs", 1)),
        patience=int(t_cfg.get("patience", 5)),
        scheduler_type=str(t_cfg.get("scheduler_type", "plateau")),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.1)),
        min_lr_ratio=float(t_cfg.get("min_lr_ratio", 0.01)),
        ema_decay=float(t_cfg.get("ema_decay", 0.0)),
        device=device,
        use_amp=bool(t_cfg.get("use_amp", base_cfg.runtime.use_amp)),
        seed=seed,
    )

    result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        checkpoint_dir=output_dir,
        metrics_dir=metrics_dir,
    )
    build_benchmark_summary(
        metrics_dir=metrics_dir,
        out_csv=metrics_dir.parent / "benchmark_summary.csv",
        out_json=metrics_dir.parent / "benchmark_summary.json",
    )
    return result


def train_birnn_crf(cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Train and evaluate the BiRNN-CRF baseline with the same pipeline as BiLSTM-CRF."""
    return train_recurrent_crf(BiRNNCRF, cfg, **kwargs, model_name=BiRNNCRF.MODEL_NAME)


def train_hmm(
    cfg: dict[str, Any],
    *,
    split_mode: str,
    output_dir: Path,
    metrics_dir: Path,
    smoke_test: bool,
    **_: Any,  # The HMM has no epochs, batches, or device
) -> dict[str, Any]:
    """Fit the HMM on train, evaluate it on test, and save the model and its metrics."""
    _, train_tokens, _, train_tags, _ = load_text_split("train", split_mode=split_mode)
    _, test_tokens, _, test_tags, _ = load_text_split("test", split_mode=split_mode)
    if smoke_test:
        train_tokens, train_tags = train_tokens[:64], train_tags[:64]
        test_tokens, test_tags = test_tokens[:32], test_tags[:32]

    tagger = HMMTagger(load_labels_json()["labels"], HMMConfig.model_validate(cfg["model"]))
    tagger.fit(train_tokens, train_tags)
    model_path = tagger.save(output_dir / tagger.MODEL_NAME)

    # Same latency protocol as NeuralSequenceTrainer: one document at a time, first 200 documents
    latencies_ms = []
    for tokens in test_tokens[:200]:
        start = time.perf_counter()
        tagger.predict([tokens])
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    report = evaluate_bio_predictions(
        true_tags=test_tags,
        pred_tags=tagger.predict(test_tokens),
        model_name=tagger.MODEL_NAME,
        split_name="test",
        split_mode=split_mode,
        latencies_ms=latencies_ms,
        param_count=tagger.param_count,
        checkpoint_size_mb=model_path.stat().st_size / (1024 * 1024),
        extra_metadata={"config": cfg["model"]},
    )
    metrics_path = save_metrics_report(
        report, metrics_dir / f"{tagger.MODEL_NAME}_{split_mode}.json"
    )
    logger.info(
        "Saved test metrics to %s (micro_f1=%.4f, sf_macro_f1=%.4f)",
        metrics_path,
        report["micro_f1"],
        report["support_filtered_macro_f1"],
    )
    build_benchmark_summary(
        metrics_dir=metrics_dir,
        out_csv=metrics_dir.parent / "benchmark_summary.csv",
        out_json=metrics_dir.parent / "benchmark_summary.json",
    )
    return {"test_metrics": report, "metrics_path": str(metrics_path)}


def _load_layoutlmv3_records(
    split_name: str,
    split_mode: str,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    ds = LayoutLMv3RawDataset(split_name=split_name, split_mode=split_mode)  # type: ignore[arg-type]
    df = ds.df.iloc[:limit] if limit is not None else ds.df
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        records.append(
            {
                "sample_id": str(row["sample_id"]),
                "image_path": str(row["image_path"]),
                "tokens": [str(t) for t in row["tokens"]],
                "bboxes": [[int(c) for c in box] for box in row["bboxes"]],
                "bio_tags": [str(tag) for tag in row["bio_tags"]],
                "label_ids": [int(lid) for lid in row["label_ids"]],
            }
        )
    return records, ds.raw_dir


def train_layoutlmv3(
    cfg: dict[str, Any],
    *,
    split_mode: str,
    output_dir: Path,
    metrics_dir: Path,
    max_epochs: int | None,
    batch_size: int | None,
    smoke_test: bool,
    device: str,
) -> dict[str, Any]:
    """Fine-tune and evaluate LayoutLMv3 on WildReceipt (`apply_ocr=False`)."""
    base_cfg = load_base_config()
    labels_cfg = load_labels_json()
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    seed = int(t_cfg.get("seed", base_cfg.project.seed))
    set_seed(seed)

    eff_batch_size = batch_size or int(t_cfg.get("batch_size", 4))
    eff_epochs = max_epochs or int(t_cfg.get("max_epochs", 20))
    if smoke_test and max_epochs is None:
        eff_epochs = 1

    tr_limit = 8 if smoke_test else None
    eval_limit = 4 if smoke_test else None
    train_records, raw_dir = _load_layoutlmv3_records("train", split_mode, limit=tr_limit)
    val_records, _ = _load_layoutlmv3_records("val", split_mode, limit=eval_limit)
    test_records, _ = _load_layoutlmv3_records("test", split_mode, limit=eval_limit)

    use_word_pooling = bool(
        m_cfg.get("use_word_pooling", t_cfg.get("use_word_pooling", False))
    )
    use_o_context_split = bool(
        m_cfg.get("use_o_context_split", t_cfg.get("use_o_context_split", False))
    )
    num_msd = int(m_cfg.get("num_msd", t_cfg.get("num_msd", 5)))
    head_dropout = float(m_cfg.get("head_dropout", t_cfg.get("head_dropout", 0.2)))
    bbox_jitter = int(t_cfg.get("bbox_jitter", m_cfg.get("bbox_jitter", 0)))
    val_metric = str(t_cfg.get("val_metric", m_cfg.get("val_metric", "sf_macro_f1")))

    head_lr_multiplier = float(
        t_cfg.get("head_lr_multiplier", m_cfg.get("head_lr_multiplier", 1.0))
    )
    lr_scheduler = str(
        t_cfg.get(
            "lr_scheduler",
            t_cfg.get("scheduler_type", m_cfg.get("lr_scheduler", "linear")),
        )
    )
    label_smoothing = float(t_cfg.get("label_smoothing", m_cfg.get("label_smoothing", 0.0)))
    class_weight_power = float(
        t_cfg.get("class_weight_power", m_cfg.get("class_weight_power", 0.0))
    )
    class_weight_max = float(t_cfg.get("class_weight_max", m_cfg.get("class_weight_max", 2.0)))
    ema_decay = float(t_cfg.get("ema_decay", m_cfg.get("ema_decay", 0.0)))

    tagger = LayoutLMv3Tagger(
        pretrained_model_name=str(m_cfg.get("pretrained_model_name", "microsoft/layoutlmv3-base")),
        num_labels=int(labels_cfg["num_labels"]),
        id2label=labels_cfg["id2label"],
        label2id=labels_cfg["label2id"],
        max_length=int(m_cfg.get("max_length", 512)),
        stride=int(m_cfg.get("stride", 128)),
        use_iob2_repair=bool(m_cfg.get("use_iob2_repair", True)),
        use_word_pooling=use_word_pooling,
        use_o_context_split=use_o_context_split,
        num_msd=num_msd,
        head_dropout=head_dropout,
        bbox_jitter=bbox_jitter,
        val_metric=val_metric,
        head_lr_multiplier=head_lr_multiplier,
        lr_scheduler=lr_scheduler,
        label_smoothing=label_smoothing,
        class_weight_power=class_weight_power,
        class_weight_max=class_weight_max,
        ema_decay=ema_decay,
    )

    result = tagger.fit(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        split_mode=split_mode,
        raw_dir=raw_dir,
        batch_size=eff_batch_size,
        grad_accum_steps=1 if smoke_test else int(t_cfg.get("grad_accum_steps", 4)),
        eval_batch_size=int(t_cfg.get("eval_batch_size", 8)),
        lr=float(t_cfg.get("lr", 3e-5)),
        head_lr_multiplier=head_lr_multiplier,
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        lr_scheduler=lr_scheduler,
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.1)),
        label_smoothing=label_smoothing,
        class_weight_power=class_weight_power,
        class_weight_max=class_weight_max,
        ema_decay=ema_decay,
        bbox_jitter=bbox_jitter,
        val_metric=val_metric,
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        max_epochs=eff_epochs,
        min_epochs=1 if smoke_test else int(t_cfg.get("min_epochs", 3)),
        patience=int(t_cfg.get("patience", 5)),
        fp16=bool(t_cfg.get("fp16", base_cfg.runtime.use_amp)),
        cache_features=bool(t_cfg.get("cache_features", True)),
        device=device,
        seed=seed,
        checkpoint_dir=output_dir,
        metrics_dir=metrics_dir,
    )
    build_benchmark_summary(
        metrics_dir=metrics_dir,
        out_csv=metrics_dir.parent / "benchmark_summary.csv",
        out_json=metrics_dir.parent / "benchmark_summary.json",
    )
    return result


# Teammates can register additional runners (`bert`) here
MODEL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "hmm": train_hmm,
    "birnn_crf": partial(train_recurrent_crf, BiRNNCRF, model_name=BiRNNCRF.MODEL_NAME),
    "bilstm_crf": partial(train_recurrent_crf, BiLSTMCRF, model_name="bilstm_crf"),
    "bigru_crf": partial(train_recurrent_crf, BiGRUCRF, model_name="bigru_crf"),
    "layoutlmv3": train_layoutlmv3,
}

DEFAULT_CONFIGS: dict[str, str] = {
    "bigru_crf": "configs/models/bigru_crf.yaml",
    "bilstm_crf": "configs/models/bilstm_crf.yaml",
    "birnn_crf": "configs/models/birnn_crf.yaml",
    "hmm": "configs/models/hmm.yaml",
    "layoutlmv3": "configs/models/layoutlmv3.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate an IDP sequence tagger.")
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_REGISTRY.keys()),
        help="Model architecture key from MODEL_REGISTRY.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to model YAML config (defaults to configs/models/<model>.yaml).",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=["official"],
        help="Override split protocol (`official`).",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints",
        help="Root directory where `<model>/best_model.pt` will be saved.",
    )
    parser.add_argument(
        "--metrics-dir",
        default="reports/metrics",
        help="Directory where `<model>_<split>.json` metrics will be saved.",
    )
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max_epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size.")
    parser.add_argument("--device", default="auto", help="Runtime device (`auto`, `cpu`, `cuda`).")
    parser.add_argument(
        "--smoke-test",
        "--smoke",
        dest="smoke_test",
        action="store_true",
        help="Run a fast local CPU smoke test on a small WildReceipt subset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = load_base_config()
    logging.basicConfig(
        level=getattr(logging, base_cfg.logging.level.upper(), logging.INFO),
        format=base_cfg.logging.format,
    )

    config_path = args.config or DEFAULT_CONFIGS[args.model]
    cfg = load_yaml(config_path)
    split_mode = args.split or str(cfg.get("training", {}).get("split_mode", "official"))

    runner = MODEL_REGISTRY[args.model]
    logger.info("Starting training run: model=%s | split=%s | smoke=%s", args.model, split_mode, args.smoke_test)
    runner(
        cfg,
        split_mode=split_mode,
        output_dir=Path(args.output_dir),
        metrics_dir=Path(args.metrics_dir),
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        smoke_test=args.smoke_test,
        device=args.device,
    )


if __name__ == "__main__":
    main()
