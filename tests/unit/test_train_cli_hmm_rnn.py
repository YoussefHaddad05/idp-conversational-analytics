"""End-to-end smoke tests for the `hmm` and `birnn_crf` entries in scripts/train.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from idp_analytics.config import resolve_path


@pytest.mark.unit
@pytest.mark.parametrize("model", ["hmm", "birnn_crf"])
def test_train_cli_smoke(model: str, tmp_path: Path) -> None:
    if not resolve_path("data/processed/train.parquet").exists():
        pytest.skip("Processed Parquets not found locally; skipping end-to-end smoke test.")

    metrics_dir = tmp_path / "reports" / "metrics"
    cmd = [sys.executable, "scripts/train.py", "--model", model, "--smoke-test", "--device", "cpu"]
    cmd += ["--output-dir", str(tmp_path / "ckpt"), "--metrics-dir", str(metrics_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=resolve_path("."))
    assert proc.returncode == 0, proc.stderr

    metrics = json.loads((metrics_dir / f"{model}_official.json").read_text(encoding="utf-8"))
    assert metrics["model_name"] == model
    assert metrics["num_docs"] == 32
    assert metrics["param_count"] > 0
    assert metrics["avg_latency_ms"] > 0
    assert metrics["checkpoint_size_mb"] > 0
    assert (metrics_dir.parent / "benchmark_summary.csv").exists()
