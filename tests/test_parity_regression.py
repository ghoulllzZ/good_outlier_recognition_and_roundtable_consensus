"""Regression gates against the published spreadsheets and original Round-0 responses."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from req_roundtable import (
    Rater,
    collect_initial_scoring_outputs,
    load_requirements_csv,
    prepare_treatment_context,
    resolve_treatment_config,
    run_roundtable,
    select_treatment_raters,
)
from req_roundtable.roundtable import issue_support_scores

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-9


@pytest.fixture(scope="module", params=["2003 - tachonet", "2009 - inventory 2.0"])
def case(request):
    doc = request.param
    reference = json.loads(
        (ROOT / "benchmarks/showcase_runs" / f"{doc}.json").read_text(encoding="utf8")
    )
    archive = ROOT / "data/replay_cache" / f"{doc}.jsonl.gz"
    requirements = load_requirements_csv(ROOT / "data/requirements" / f"{doc}.csv")
    assert requirements.to_dict("records") == reference["requirements"]
    names = sorted(row["rater"] for row in reference["model_profile"])
    assert len(names) == len(set(names)) == 5
    return reference, archive, requirements, [Rater(name, None) for name in names]


def assert_snapshot(actual, rows, keys):
    """Check every column, including string evidence, all six quality scores and booleans."""
    expected = pd.DataFrame(rows)
    assert len(actual) == len(expected)
    assert set(actual.columns) == set(expected.columns)
    actual = actual.set_index(keys, verify_integrity=True).sort_index()
    expected = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    for column in expected:
        if column in {"Q", "G", "B", "weight", "weight_raw", "confidence"}:
            pd.testing.assert_series_equal(
                actual[column],
                expected[column],
                check_dtype=False,
                check_exact=False,
                rtol=0,
                atol=TOLERANCE,
            )
        elif column == "hard_fail":
            pd.testing.assert_series_equal(actual[column], expected[column], check_exact=True)
        else:
            pd.testing.assert_series_equal(
                actual[column], expected[column], check_dtype=False, check_exact=True
            )


def test_full_method_snapshot(case, tmp_path):
    reference, archive, requirements, raters = case
    initial = collect_initial_scoring_outputs(raters, requirements, str(tmp_path), archive, True)
    stats = initial["round0_cache_stats"]
    assert stats["hits"] == len(raters) * len(requirements)
    assert stats["misses"] == stats["skip_markers"] == 0
    assert len(initial["ratings_long"]) == 4 * stats["hits"]

    result = prepare_treatment_context(
        resolve_treatment_config("full_method"),
        requirements,
        initial["ratings_long"],
        initial["issues_long"],
        [r.name for r in raters],
    )
    for table in ("outlier_events", "outlier_quality", "outlier_decisions"):
        assert_snapshot(result[table], reference[table], ["rater", "item", "dim"])
    assert_snapshot(result["model_profile"], reference["model_profile"], ["rater"])
    expected = {row["rater"]: row["weight"] for row in reference["weights"]}
    assert result["weights"] == pytest.approx(expected, abs=TOLERANCE, rel=0)
    scores = issue_support_scores(
        result["issues_long"], initial["ratings_long"], result["weights"], result["q_map"]
    )
    history = reference["round_history"][0]
    assert len(scores) == history["n_issue_candidates"]
    assert (scores["S_issue"] >= 0.6).sum() == history["n_team_issues_ge_theta"]


def calibrated(confidence):
    for lower, value in [(1, 1), (0.9, 0.8), (0.8, 0.5)]:
        if confidence >= lower:
            return value
    return 0.3 if confidence > 0.6 else 0.1


def baseline_from_raw(archive, names):
    # The published snapshots contain only the full treatment. Calculate both
    # baseline oracles directly from the records without using engine helpers.
    weighted = defaultdict(float)
    totals = defaultdict(float)
    issues = defaultdict(float)
    with gzip.open(archive, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["rater"] not in names:
                continue
            payload = row["content"]["payload"]
            flagged = {issue["type"].strip().upper() for issue in payload.get("issues") or []}
            for dim in "UACV":
                key = row["item"], dim
                influence = calibrated(float(payload["confidences"][dim])) / len(names)
                weighted[key] += influence * float(payload["scores"][dim])
                totals[key] += influence
                if dim in flagged:
                    issues[key] += influence
    return {key: value / totals[key] for key, value in weighted.items()}, dict(issues)


@pytest.mark.parametrize("name", ["equal_weight_aggregation", "single_llm"])
def test_offline_baseline(case, name, tmp_path):
    _, archive, requirements, raters = case
    treatment = resolve_treatment_config(name)
    selected = select_treatment_raters(raters, treatment, "qwen" if name == "single_llm" else "")
    names = [r.name for r in selected]
    assert names == (["qwen"] if name == "single_llm" else [r.name for r in raters])
    result = run_roundtable(
        selected,
        requirements,
        {"qwen": 1.0},
        max_rounds=2,
        topk_issues=10,
        theta=0.6,
        eps_score=0.25,
        tau_jacc=0.9,
        out_dir=str(tmp_path),
        treatment=treatment,
        round0_cache_dir=archive,
        require_round0_cache=True,
    )
    assert result["run_meta"]["round0_cache_hits"] == len(names) * len(requirements)
    assert result["run_meta"]["round0_cache_misses"] == 0
    assert result["final_round"] == 0
    assert result["weights"] == {n: 1 / len(names) for n in names}
    for table in (
        "outlier_events",
        "outlier_quality",
        "outlier_decisions",
        "candidate_pairs",
        "q_map",
    ):
        assert result[table].empty
    expected_scores, expected_issues = baseline_from_raw(archive, names)
    scores = result["team_scores_by_round"][0].set_index(["item", "dim"], verify_integrity=True)
    issues = result["issue_scores_by_round"][0].set_index(["item", "type"], verify_integrity=True)
    assert scores["team_score"].to_dict() == pytest.approx(expected_scores, abs=TOLERANCE, rel=0)
    assert issues["S_issue"].to_dict() == pytest.approx(expected_issues, abs=TOLERANCE, rel=0)
