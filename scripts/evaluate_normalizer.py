"""Evaluate receipt normalization on the frozen WildReceipt validation split only."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from idp_analytics.storage.normalizer import normalize_receipt
from idp_analytics.storage.receipt_spans import parse_amount

FIELDS = {
    "TOTAL": "total_amount",
    "SUBTOTAL": "subtotal",
    "TAX": "tax_amount",
    "TIPS": "tip_amount",
}


def amounts(words, tags, field):
    """Keep every monetary span in reading order, without looking at other fields."""
    spans = []
    for i, tag in enumerate(tags):
        if tag != "B-" + field:
            continue
        j = i + 1
        while j < len(tags) and tags[j] == "I-" + field:
            j += 1
        spans.append(parse_amount(" ".join(words[i:j])))
    return spans


def predictions(args, rows):
    if args.predictions:
        saved = json.loads(args.predictions.read_text(encoding="utf-8"))
        if set(saved) != {r["sample_id"] for r in rows}:
            raise ValueError("Expected one word-level tag list per validation ID")
        return [saved[r["sample_id"]] for r in rows]
    from idp_analytics.models.neural import BiGRUCRF, BiLSTMCRF

    classes = {"bigru_crf": BiGRUCRF, "bilstm_crf": BiLSTMCRF}
    kwargs = {}
    if args.model == "layoutlmv3":
        from idp_analytics.models.transformers.layoutlmv3 import LayoutLMv3Tagger

        classes[args.model] = LayoutLMv3Tagger
        kwargs = {
            "bboxes": [r["bboxes"] for r in rows],
            "image_paths": [str(r["image"]) for r in rows],
        }
    path = args.checkpoint or Path("artifacts/checkpoints") / (
        "layoutlmv3" if args.model == "layoutlmv3" else args.model + "_best_model.pt"
    )
    tagger = classes[args.model].load(path, device=args.device)
    # The layout tagger decodes all supplied images up front. Bound peak CPU memory.
    if kwargs:
        output = []
        for start in range(0, len(rows), 4):
            batch = rows[start:start + 4]
            output.extend(tagger.predict([r["tokens"] for r in batch],
                          **{key: vals[start:start+4] for key,vals in kwargs.items()},
                          device=args.device, batch_size=2))
            print(f"Predicted {len(output)}/{len(rows)}", flush=True)
        return output
    return tagger.predict([r["tokens"] for r in rows], device=args.device, batch_size=8)


def evaluate(rows, tags, model, use_ocr):
    totals = {field: Counter() for field in FIELDS}
    checks, retries, flags = Counter(), Counter(), Counter()
    changes = []
    for row, pred in zip(rows, tags, strict=True):
        sid, words = row["sample_id"], row["tokens"]
        result = normalize_receipt(
            sid,
            words,
            pred,
            row["bboxes"],
            extraction_model=model,
            image_path=row["image"] if use_ocr else None,
        )
        retries[result.ocr_recheck] += 1
        flags.update(result.anomaly_flags)
        checks["needs_review"] += result.needs_review
        checks["reconciled"] += result.math_reconciled is True
        checks["mismatched"] += result.math_reconciled is False
        checks["uncheckable"] += result.math_reconciled is None
        checks["with_items"] += bool(result.line_items)
        checks["with_line_sum"] += result.line_items_sum is not None
        for field, attr in FIELDS.items():
            counts = totals[field]
            gold = amounts(words, row["bio_tags"], field)
            values = {v for v in gold if v is not None}
            raw = [v for v in amounts(words, pred, field) if v is not None]
            first, last = (raw[0], raw[-1]) if raw else (None, None)
            final = getattr(result, attr)
            if not gold:
                counts["absent"] += 1
                counts["raw_when_absent"] += first is not None
                counts["normalized_when_absent"] += final is not None
                continue
            if len(values) != 1:
                counts["ambiguous" if values else "unparseable"] += 1
                continue
            target = next(iter(values))
            counts["scored"] += 1
            counts["first_correct"] += first == target
            counts["last_correct"] += last == target
            counts["normalized_correct"] += final == target
            counts["fixed"] += first != target == final
            counts["regressed"] += first == target != final
            counts["missing_after"] += final is None
            if first != final or final != target:
                changes.append(
                    dict(
                        sample_id=sid,
                        field=field,
                        gold=target,
                        first=first,
                        last=last,
                        normalized=final,
                        flags=result.anomaly_flags,
                    )
                )
    return dict(
        model=model,
        split="official/val",
        documents=len(rows),
        ocr_requested=use_ocr,
        baseline="First parseable BIO span, with last span for sensitivity",
        scoring="Exact decimal equality against a single distinct parseable gold value",
        fields=totals,
        checks=checks,
        ocr=retries,
        flags=flags,
    ), changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["bigru_crf", "bilstm_crf", "layoutlmv3"], required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--predictions", type=Path, help="JSON object mapping sample_id to BIO tags")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    data = Path("data/processed")
    manifest = json.loads((data / "splits_wildreceipt.json").read_text())
    rows = pd.read_parquet(data / "val.parquet").to_dict("records")
    ids = {row["sample_id"] for row in rows}
    if (
        len(ids) != len(rows)
        or len(rows) != 253
        or ids != set(manifest["val"])
        or ids.intersection(manifest["train"] + manifest["test"])
    ):
        raise ValueError("Validation manifest mismatch")
    for row in rows:
        row["tokens"] = list(row["tokens"])
        row["bboxes"] = [list(map(int, box)) for box in row["bboxes"]]
        row["image"] = (Path("data/raw/wildreceipt") / row["image_path"]).resolve()
    tags = predictions(args, rows)
    if len(tags) != len(rows):
        raise ValueError("Prediction count mismatch")
    cache = {r["sample_id"]: list(p) for r, p in zip(rows, tags, strict=True)}
    if not args.predictions:
        (data / f"{args.model}_val_predictions.json").write_text(json.dumps(cache))
    report, changes = evaluate(rows, tags, args.model, args.ocr)
    suffix = "_ocr" if args.ocr else ""
    name = f"normalizer_{args.model}_val{suffix}"
    (data / f"{name}_errors.json").write_text(json.dumps(changes, default=str, indent=2))
    output = Path("reports") / f"{name}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
