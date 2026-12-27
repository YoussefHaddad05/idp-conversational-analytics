"""Generate rubric-required token accuracy, confusion matrices, and 300-DPI benchmark plots.

Evaluates all 5 locked WildReceipt checkpoints offline on the official test split (472 docs)
without modifying `reports/metrics/*_official.json` or `reports/benchmark_summary.*`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from idp_analytics.config import resolve_path
from idp_analytics.data.bio_converter import load_labels_json
from idp_analytics.data.pytorch_dataset import LayoutLMv3RawDataset, load_text_split
from idp_analytics.evaluation.metrics import evaluate_bio_predictions
from idp_analytics.models.hmm.model import HMMTagger
from idp_analytics.models.neural.bigru_crf import BiGRUCRF
from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF
from idp_analytics.models.neural.rnn import BiRNNCRF
from idp_analytics.models.transformers.layoutlmv3 import LayoutLMv3Tagger

MODEL_ORDER: tuple[str, ...] = (
    "layoutlmv3",
    "bigru_crf",
    "bilstm_crf",
    "birnn_crf",
    "hmm",
)

DISPLAY_NAMES: dict[str, str] = {
    "layoutlmv3": "LayoutLMv3",
    "bigru_crf": "BiGRU-CRF",
    "bilstm_crf": "BiLSTM-CRF",
    "birnn_crf": "BiRNN-CRF",
    "hmm": "HMM",
}

CHECKPOINT_PATHS: dict[str, Path] = {
    "layoutlmv3": Path("artifacts/checkpoints/layoutlmv3"),
    "bigru_crf": Path("artifacts/checkpoints/bigru_crf_best_model.pt"),
    "bilstm_crf": Path("artifacts/checkpoints/bilstm_crf_best_model.pt"),
    "birnn_crf": Path("artifacts/checkpoints/birnn_crf_best_model.pt"),
    "hmm": Path("artifacts/checkpoints/hmm_best_model.pt"),
}


def _strip_bio_prefix(tag: str) -> str:
    if tag == "O":
        return "O"
    if tag.startswith(("B-", "I-")):
        return tag[2:]
    return tag


def _predict_test_tags(
    model_name: str,
    *,
    device: str = "cpu",
) -> tuple[list[list[str]], list[list[str]]]:
    """Run offline inference on official test split (472 docs) using locked checkpoint."""
    ckpt_path = resolve_path(CHECKPOINT_PATHS[model_name])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked checkpoint for '{model_name}' at '{ckpt_path}'.")

    if model_name == "layoutlmv3":
        ds = LayoutLMv3RawDataset(split_name="test", split_mode="official")
        df = ds.df
        tokens = [[str(t) for t in row] for row in df["tokens"].tolist()]
        bboxes = [[[int(c) for c in box] for box in row] for row in df["bboxes"].tolist()]
        true_tags = [[str(tag) for tag in row] for row in df["bio_tags"].tolist()]
        image_paths = [str(p) for p in df["image_path"].tolist()]
        tagger = LayoutLMv3Tagger.load(ckpt_path, device=device)
        pred_tags = tagger.predict(
            tokens,
            bboxes=bboxes,
            image_paths=image_paths,
            raw_dir=ds.raw_dir,
            device=device,
            batch_size=8,
        )
        return true_tags, pred_tags

    _, tokens, _, true_tags, _ = load_text_split("test", split_mode="official")
    if model_name == "hmm":
        hmm = HMMTagger.load(ckpt_path)
        return true_tags, hmm.predict(tokens)

    cls_map = {
        "bigru_crf": BiGRUCRF,
        "bilstm_crf": BiLSTMCRF,
        "birnn_crf": BiRNNCRF,
    }
    model = cls_map[model_name].load(ckpt_path, device=device)
    pred_tags = model.predict(tokens, device=device, batch_size=32)
    return true_tags, pred_tags


def _compute_token_metrics_and_cm(
    true_tags: list[list[str]],
    pred_tags: list[list[str]],
    cm_labels: list[str],
) -> dict[str, Any]:
    """Compute exact token accuracies and 13x13 entity confusion matrix."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(cm_labels)}
    n_labels = len(cm_labels)
    counts = np.zeros((n_labels, n_labels), dtype=np.int64)

    total_tokens = 0
    exact_bio_correct = 0
    non_o_tokens = 0
    non_o_bio_correct = 0
    collapsed_correct = 0
    collapsed_non_o_correct = 0

    for t_seq, p_seq in zip(true_tags, pred_tags, strict=True):
        for t_tok, p_tok in zip(t_seq, p_seq, strict=True):
            total_tokens += 1
            if t_tok == p_tok:
                exact_bio_correct += 1
            t_ent = _strip_bio_prefix(t_tok)
            p_ent = _strip_bio_prefix(p_tok)
            if t_ent == p_ent:
                collapsed_correct += 1
            if t_tok != "O":
                non_o_tokens += 1
                if t_tok == p_tok:
                    non_o_bio_correct += 1
                if t_ent == p_ent:
                    collapsed_non_o_correct += 1
            counts[label_to_idx[t_ent], label_to_idx[p_ent]] += 1

    row_sums = counts.sum(axis=1, keepdims=True)
    row_pct = np.where(row_sums > 0, (counts / np.maximum(row_sums, 1)) * 100.0, 0.0)

    off_diag: list[dict[str, Any]] = []
    for r_idx, t_lbl in enumerate(cm_labels):
        row_total = int(row_sums[r_idx, 0])
        for c_idx, p_lbl in enumerate(cm_labels):
            if r_idx == c_idx:
                continue
            cnt = int(counts[r_idx, c_idx])
            if cnt > 0:
                off_diag.append(
                    {
                        "true_label": t_lbl,
                        "pred_label": p_lbl,
                        "count": cnt,
                        "pct_of_true": round(
                            (cnt / row_total * 100.0) if row_total > 0 else 0.0, 2
                        ),
                    }
                )
    off_diag.sort(key=lambda item: (-item["count"], item["true_label"], item["pred_label"]))

    return {
        "total_tokens": total_tokens,
        "non_o_tokens": non_o_tokens,
        "overall_token_accuracy": round(exact_bio_correct / max(total_tokens, 1), 6),
        "non_o_token_accuracy": round(non_o_bio_correct / max(non_o_tokens, 1), 6),
        "collapsed_entity_token_accuracy": round(collapsed_correct / max(total_tokens, 1), 6),
        "collapsed_non_o_accuracy": round(collapsed_non_o_correct / max(non_o_tokens, 1), 6),
        "confusion_matrix_counts": counts.tolist(),
        "confusion_matrix_row_pct": np.round(row_pct, 2).tolist(),
        "top_confusions": off_diag[:10],
    }


def _plot_single_cm(
    row_pct: np.ndarray,
    counts: np.ndarray,
    labels: list[str],
    *,
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    """Render publication-quality 300-DPI row-normalized 13x13 confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10.5, 8.6), facecolor="white")
    im = ax.imshow(row_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Entity Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Entity Class", fontsize=11, fontweight="bold", labelpad=8)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = float(row_pct[i, j])
            raw_cnt = int(counts[i, j])
            if raw_cnt == 0:
                continue
            txt = f"{val:.1f}" if val >= 0.1 else "<0.1"
            color = "white" if val >= 50.0 else "#0f172a"
            weight = "bold" if i == j else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.8, fontweight=weight)

    ax.set_title(f"{title}\n{subtitle}", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def _plot_side_by_side_cm(
    lvm_pct: np.ndarray,
    lvm_cnt: np.ndarray,
    hmm_pct: np.ndarray,
    hmm_cnt: np.ndarray,
    labels: list[str],
    *,
    lvm_sub: str,
    hmm_sub: str,
    out_path: Path,
) -> None:
    """Render side-by-side LayoutLMv3 vs HMM 13x13 confusion matrices for slides/report."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), facecolor="white", sharey=True)
    panels = [
        (axes[0], lvm_pct, lvm_cnt, f"LayoutLMv3 ({lvm_sub})"),
        (axes[1], hmm_pct, hmm_cnt, f"HMM Baseline ({hmm_sub})"),
    ]
    im = None
    for idx, (ax, pct, cnts, ptitle) in enumerate(panels):
        im = ax.imshow(pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Predicted Entity Class", fontsize=10, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("True Entity Class", fontsize=10, fontweight="bold")
        ax.set_title(ptitle, fontsize=11.5, fontweight="bold", pad=10)

        for i in range(len(labels)):
            for j in range(len(labels)):
                val = float(pct[i, j])
                if int(cnts[i, j]) == 0:
                    continue
                txt = f"{val:.1f}" if val >= 0.1 else "<0.1"
                color = "white" if val >= 50.0 else "#0f172a"
                weight = "bold" if i == j else "normal"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.0, fontweight=weight)

    fig.subplots_adjust(right=0.91, wspace=0.08)
    cbar_ax = fig.add_axes([0.925, 0.18, 0.015, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=10, fontweight="bold")
    fig.suptitle(
        "Entity Confusion Matrix Comparison: Multimodal Transformer (LayoutLMv3) vs. Generative HMM",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_model_comparison(results: list[dict[str, Any]], out_path: Path) -> None:
    """Grouped bar chart of Micro-F1, Macro-F1, Overall Token Acc, and Non-O Token Acc."""
    models = [DISPLAY_NAMES[r["model_name"]] for r in results]
    micro_f1 = [r["micro_f1"] * 100.0 for r in results]
    macro_f1 = [r["macro_f1"] * 100.0 for r in results]
    tok_acc = [r["overall_token_accuracy"] * 100.0 for r in results]
    non_o_acc = [r["non_o_token_accuracy"] * 100.0 for r in results]

    x = np.arange(len(models))
    width = 0.19
    series = [
        ("Micro-F1 (IOB2)", micro_f1, "#0f766e"),
        ("Macro-F1 (12 Entities)", macro_f1, "#2563eb"),
        ("Overall Token Acc", tok_acc, "#475569"),
        ("Non-O Entity Token Acc", non_o_acc, "#d97706"),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 6.4), facecolor="white")
    for offset_idx, (label, vals, color) in enumerate(series):
        pos = x + (offset_idx - 1.5) * width
        bars = ax.bar(pos, vals, width, label=label, color=color, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.45,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax.set_ylim(68.0, 102.5)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "WildReceipt Official Test Split (472 Receipts): Entity-Level F1 vs. Token-Level Accuracy",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def _plot_latency_pareto(results: list[dict[str, Any]], out_path: Path) -> None:
    """Latency (log scale ms/doc) vs Micro-F1 (%) scatter with size scaled by checkpoint MB."""
    fig, ax = plt.subplots(figsize=(10.8, 6.2), facecolor="white")

    colors = {
        "layoutlmv3": "#0f766e",
        "bigru_crf": "#2563eb",
        "bilstm_crf": "#7c3aed",
        "birnn_crf": "#d97706",
        "hmm": "#64748b",
    }
    offsets = {
        "layoutlmv3": (-78, -68),
        "bigru_crf": (20, 34),
        "bilstm_crf": (-175, 0),
        "birnn_crf": (26, -38),
        "hmm": (18, 18),
    }

    # Plot Pareto frontier connecting non-dominated accuracy/speed trade-offs: hmm -> bigru_crf -> layoutlmv3
    frontier_names = ["hmm", "bigru_crf", "layoutlmv3"]
    by_name = {r["model_name"]: r for r in results}
    fx = [by_name[n]["avg_latency_ms"] for n in frontier_names]
    fy = [by_name[n]["micro_f1"] * 100.0 for n in frontier_names]
    ax.plot(fx, fy, linestyle="--", color="#94a3b8", linewidth=1.4, label="Pareto Frontier", zorder=1)

    for r in results:
        name = r["model_name"]
        lat = float(r["avg_latency_ms"])
        f1 = float(r["micro_f1"]) * 100.0
        size_mb = float(r["checkpoint_size_mb"])
        marker_sz = max(70.0, 55.0 + 18.0 * np.sqrt(size_mb) * 1.4)
        ax.scatter(
            lat,
            f1,
            s=marker_sz,
            color=colors[name],
            alpha=0.9,
            edgecolors="white",
            linewidth=1.5,
            zorder=3,
        )
        dx, dy = offsets[name]
        lbl = f"{DISPLAY_NAMES[name]}\n{f1:.2f}% | {lat:.1f} ms | {size_mb:.2f} MB"
        ax.annotate(
            lbl,
            xy=(lat, f1),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "alpha": 0.94},
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.9},
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.75, 180.0)
    ax.set_ylim(79.5, 97.5)
    ax.set_xlabel("Average CPU Inference Latency (ms / receipt, log scale)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Strict Micro-F1 (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Accuracy vs. Latency Trade-Off (Bubble Area Scaled to Checkpoint Size)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def _plot_per_entity_heatmap(
    official_reports: dict[str, dict[str, Any]],
    entity_types: list[str],
    out_path: Path,
) -> None:
    """5 models x 12 entities F1% heatmap sourced from locked *_official.json."""
    matrix = np.zeros((len(MODEL_ORDER), len(entity_types)), dtype=np.float64)
    for i, name in enumerate(MODEL_ORDER):
        per_ent = official_reports[name]["per_entity"]
        for j, ent in enumerate(entity_types):
            matrix[i, j] = float(per_ent.get(ent, {}).get("f1", 0.0)) * 100.0

    fig, ax = plt.subplots(figsize=(13.5, 4.8), facecolor="white")
    im = ax.imshow(matrix, interpolation="nearest", cmap="YlGnBu", vmin=55.0, vmax=100.0, aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Strict Entity F1 (%)", fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(len(entity_types)))
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_xticklabels(entity_types, rotation=32, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_yticklabels([DISPLAY_NAMES[m] for m in MODEL_ORDER], fontsize=10, fontweight="bold")

    for i in range(len(MODEL_ORDER)):
        for j in range(len(entity_types)):
            val = float(matrix[i, j])
            color = "white" if val >= 84.0 else "#0f172a"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    ax.set_title(
        "Per-Entity F1 (%) Across All 12 WildReceipt Classes (Official Test Split, n = 472)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate test token accuracy, confusion matrices, and plots.")
    parser.add_argument("--device", default="cpu", help="Torch inference device (default: cpu).")
    args = parser.parse_args()

    labels_cfg = load_labels_json()
    entity_types = [str(e) for e in labels_cfg["entity_types"]]
    cm_labels = [*entity_types, "O"]

    metrics_dir = resolve_path("reports/metrics")
    eval_dir = resolve_path("reports/evaluation")
    fig_dir = resolve_path("reports/figures")
    eval_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    official_reports: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    print("=== Running Offline Evaluation & Parity Verification (472 Official Test Docs) ===")
    for name in MODEL_ORDER:
        official_path = metrics_dir / f"{name}_official.json"
        official = json.loads(official_path.read_text(encoding="utf-8"))
        official_reports[name] = official

        true_tags, pred_tags = _predict_test_tags(name, device=args.device)
        bio_check = evaluate_bio_predictions(
            true_tags=true_tags,
            pred_tags=pred_tags,
            model_name=name,
            split_name="test",
            split_mode="official",
        )

        deltas = {
            "micro_f1_delta": abs(float(bio_check["micro_f1"]) - float(official["micro_f1"])),
            "macro_f1_delta": abs(float(bio_check["macro_f1"]) - float(official["macro_f1"])),
            "exact_doc_delta": abs(
                float(bio_check["exact_match_doc_accuracy"])
                - float(official["exact_match_doc_accuracy"])
            ),
        }
        max_delta = max(deltas.values())
        if max_delta > 1e-4:
            raise RuntimeError(
                f"Parity check FAILED for {name}: max_delta={max_delta:.6f} deltas={deltas}"
            )

        tok_cm = _compute_token_metrics_and_cm(true_tags, pred_tags, cm_labels)
        entry = {
            "model_name": name,
            "display_name": DISPLAY_NAMES[name],
            "num_docs": len(true_tags),
            "micro_f1": round(float(official["micro_f1"]), 6),
            "macro_f1": round(float(official["macro_f1"]), 6),
            "support_filtered_macro_f1": round(float(official["support_filtered_macro_f1"]), 6),
            "exact_match_doc_accuracy": round(float(official["exact_match_doc_accuracy"]), 6),
            "avg_latency_ms": float(official["avg_latency_ms"]),
            "checkpoint_size_mb": float(official["checkpoint_size_mb"]),
            "param_count": int(official["param_count"]),
            "parity_deltas": {k: round(v, 8) for k, v in deltas.items()},
            **tok_cm,
        }
        results.append(entry)

        print(
            f"PARITY OK | {name:10s} | micro_f1={bio_check['micro_f1']:.6f} (d={deltas['micro_f1_delta']:.1e}) "
            f"| tok_acc={entry['overall_token_accuracy']*100:.2f}% | non_o_acc={entry['non_o_token_accuracy']*100:.2f}%"
        )

        # Individual 300-DPI Confusion Matrix plot
        pct_arr = np.asarray(entry["confusion_matrix_row_pct"], dtype=np.float64)
        cnt_arr = np.asarray(entry["confusion_matrix_counts"], dtype=np.int64)
        subtitle = (
            f"Overall Token Acc: {entry['overall_token_accuracy']*100:.2f}%  |  "
            f"Non-O Entity Acc: {entry['non_o_token_accuracy']*100:.2f}%  |  "
            f"Micro-F1: {entry['micro_f1']*100:.2f}%"
        )
        _plot_single_cm(
            pct_arr,
            cnt_arr,
            cm_labels,
            title=f"{DISPLAY_NAMES[name]} — Entity Confusion Matrix (WildReceipt Official Test, n=472)",
            subtitle=subtitle,
            out_path=fig_dir / f"cm_{name}.png",
        )

    # Save JSON + CSV summaries
    out_json = eval_dir / "token_accuracy_and_cm.json"
    out_json.write_text(
        json.dumps(
            {
                "split_name": "test",
                "split_mode": "official",
                "num_docs": 472,
                "cm_labels": cm_labels,
                "models": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_csv = eval_dir / "token_accuracy_summary.csv"
    csv_cols = [
        "model_name",
        "num_docs",
        "total_tokens",
        "non_o_tokens",
        "overall_token_accuracy",
        "non_o_token_accuracy",
        "collapsed_entity_token_accuracy",
        "collapsed_non_o_accuracy",
        "exact_match_doc_accuracy",
        "micro_f1",
        "macro_f1",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_cols)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in csv_cols})

    # Additional Slide & Report Figures
    by_name = {r["model_name"]: r for r in results}
    lvm, hmm = by_name["layoutlmv3"], by_name["hmm"]
    _plot_side_by_side_cm(
        np.asarray(lvm["confusion_matrix_row_pct"], dtype=np.float64),
        np.asarray(lvm["confusion_matrix_counts"], dtype=np.int64),
        np.asarray(hmm["confusion_matrix_row_pct"], dtype=np.float64),
        np.asarray(hmm["confusion_matrix_counts"], dtype=np.int64),
        cm_labels,
        lvm_sub=f"Tok Acc {lvm['overall_token_accuracy']*100:.2f}%, Non-O {lvm['non_o_token_accuracy']*100:.2f}%",
        hmm_sub=f"Tok Acc {hmm['overall_token_accuracy']*100:.2f}%, Non-O {hmm['non_o_token_accuracy']*100:.2f}%",
        out_path=fig_dir / "cm_layoutlmv3_vs_hmm.png",
    )
    _plot_model_comparison(results, fig_dir / "model_performance_comparison.png")
    _plot_latency_pareto(results, fig_dir / "latency_vs_f1_pareto.png")
    _plot_per_entity_heatmap(official_reports, entity_types, fig_dir / "per_entity_f1_heatmap.png")
    print(f"Saved JSON: {out_json}\nSaved CSV:  {out_csv}\nSaved 9 figures under: {fig_dir}")


if __name__ == "__main__":
    main()
