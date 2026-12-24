"""Run from a checkout with the ML dependencies installed. Use --smoke for a quick check."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, "-u", f"scripts/{script}.py", *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate BiGRU-CRF on WildReceipt.")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on a small subset.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    processed = ROOT / "data/processed"
    names = ["train.parquet", "val.parquet", "test.parquet"]
    attached = Path("/kaggle/input/wildreceipt-processed")
    if not all((processed / name).is_file() for name in names):
        if all((attached / name).is_file() for name in names):
            processed.mkdir(parents=True, exist_ok=True)
            for name in names:
                shutil.copy2(attached / name, processed / name)
        else:
            run("prepare_data", "--skip-audit")

    output = ROOT / "smoke" if args.smoke else ROOT
    reports = output / "reports"
    extra = ["--smoke-test", "--max-epochs", "1"] if args.smoke else []
    run(
        "train",
        "--model",
        "bigru_crf",
        "--split",
        "official",
        "--device",
        args.device,
        "--output-dir",
        str(output / "checkpoints"),
        "--metrics-dir",
        str(reports / "metrics"),
        *extra,
    )

    metrics = reports / "metrics/bigru_crf_official.json"
    result = json.loads(metrics.read_text(encoding="utf-8"))
    print("SMOKE TEST ONLY" if args.smoke else "WildReceipt official test results")
    print(json.dumps(result, indent=2))
    if not args.smoke and result["num_docs"] != 472:
        raise ValueError(
            f"Expected 472 WildReceipt test receipts, got {result['num_docs']}. "
            "Check the processed split."
        )
    export = output / "artifacts/checkpoints"
    export.mkdir(parents=True, exist_ok=True)
    checkpoint = export / "bigru_crf_best_model.pt"
    shutil.copy2(output / "checkpoints/bigru_crf/best_model.pt", checkpoint)
    print("Saved", checkpoint, metrics, reports / "benchmark_summary.csv", sep="\n")


if __name__ == "__main__":
    main()
