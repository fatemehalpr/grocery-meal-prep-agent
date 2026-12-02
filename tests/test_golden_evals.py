"""Pytest runner for the strictly synthetic golden-dataset trajectory and rubric evaluations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from evals.run_eval import DEFAULT_DATASET_PATH, evaluate_case, load_golden_dataset, run_golden_eval_suite

DATASET = load_golden_dataset(DEFAULT_DATASET_PATH)


def test_golden_dataset_schema_and_synthetic_guarantee() -> None:
    assert DATASET["synthetic_only"] is True
    assert len(DATASET["cases"]) >= 8
    seen_ids: set[str] = set()
    for case in DATASET["cases"]:
        assert case["id"] not in seen_ids
        seen_ids.add(case["id"])
        assert isinstance(case["user_prompt"], str) and case["user_prompt"].strip()
        assert "expected_trajectory" in case
        assert "expected_outcome" in case


@pytest.mark.parametrize(
    "case",
    DATASET["cases"],
    ids=[case["id"] for case in DATASET["cases"]],
)
def test_golden_eval_case_trajectory_and_rubric(case: dict[str, Any]) -> None:
    result = evaluate_case(case)
    assert result["passed"] is True, f"Case {case['id']} failed: {result['failures']}"
    assert result["score"] == 1.0


def test_golden_eval_suite_meets_full_pass_gate() -> None:
    report = run_golden_eval_suite(DEFAULT_DATASET_PATH, min_score=1.0)
    assert report["synthetic_only"] is True
    assert report["suite_passed"] is True
    assert report["passed_cases"] == report["total_cases"]
    assert report["average_score"] == 1.0


def test_infra_terraform_files_exist_and_are_strictly_synthetic() -> None:
    infra_dir = Path(__file__).resolve().parent.parent / "infra"
    for filename in ("main.tf", "variables.tf", "outputs.tf"):
        tf_file = infra_dir / filename
        assert tf_file.is_file(), f"Missing Terraform file: {tf_file}"
        content = tf_file.read_text(encoding="utf-8")
        assert len(content.strip()) > 0
        # Ensure zero hardcoded secrets/credentials
        assert "AIza" not in content
        assert "PRIVATE KEY" not in content
