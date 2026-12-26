"""Regression tests for the validation-only normalizer scoring harness."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "evaluate_normalizer", Path(__file__).parents[2] / "scripts/evaluate_normalizer.py"
)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def test_exact_amount_scoring_and_exclusions():
    total = "B-TOTAL"
    cases = [
        (["Cash", "20", "TOTAL", "15"], ["O", "O", "O", total], ["O", total, "O", total]),
        (["BalanceDue", "21.76"], ["O", total], ["O", total]),
        (["10", "20"], [total, total], [total, total]),
        (["TOTAL"], [total], [total]),
        (["5"], ["O"], [total]),
        (["$", "10.00"], [total, "I-TOTAL"], [total, "I-TOTAL"]),
    ]
    rows = [
        dict(sample_id=str(i), tokens=tokens, bio_tags=gold, bboxes=None)
        for i, (tokens, gold, _) in enumerate(cases)
    ]
    tags = [pred for _, _, pred in cases]
    report, _ = evaluator.evaluate(rows, tags, "example", False)
    counts = report["fields"]["TOTAL"]
    assert counts["scored"] == 3
    assert counts["first_correct"] == counts["normalized_correct"] == 2
    assert counts["fixed"] == counts["regressed"] == 1
    assert counts["ambiguous"] == counts["unparseable"] == counts["absent"] == 1
    assert counts["normalized_when_absent"] == 1
    with pytest.raises(ValueError):
        evaluator.evaluate(rows, tags[:-1], "example", False)
