"""Exercise every command without network credentials."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from typer.testing import CliRunner

from req_roundtable.analysis import (
    DEFAULT_GT,
    evaluate_problems_against_gt,
    format_benchmark_markdown,
    format_benchmark_table,
    load_benchmark_bundle,
)
from req_roundtable.cli import app
from req_roundtable.reporting import generate_html_report, load_run_artifact, render_html_report

ROOT = Path(__file__).resolve().parents[1]
DOC = "2003 - tachonet"
SHOWCASE = Path("benchmarks/showcase_runs/2009 - peppol.json")
pytestmark = pytest.mark.filterwarnings(
    r"ignore:datetime.datetime.utcnow\(\) is deprecated:DeprecationWarning:openpyxl\."
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.chdir(ROOT)
    with patch("requests.sessions.Session.request", side_effect=AssertionError("network")) as call:
        yield
        call.assert_not_called()


def invoke(*args):
    result = CliRunner().invoke(app, list(map(str, args)))
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def test_verified_benchmark():
    bundle = load_benchmark_bundle()
    assert bundle["scope"] == {
        "documents": 10,
        "requirements": 978,
        "units": 3912,
        "positives": 240,
        "positive_rate": 240 / 3912,
    }
    assert bundle["candidates"] == {
        "initial": 611,
        "final": 159,
        "reduction": pytest.approx(0.7398, abs=0.00005),
    }
    treatments = bundle["treatments"]
    assert len(treatments) == 9
    full = treatments["full_method"]
    assert full["mean_micro_precision"] == pytest.approx(0.264188866)
    assert full["median_micro_precision"] == pytest.approx(0.28385417)
    assert full["mean_macro_f1"] == pytest.approx(0.07109509)
    assert full["mean_predicted_count"] == 15.9
    assert full["issue_converged_rate"] == 1
    assert full["mean_rounds_executed"] == 2.9
    assert full["mean_last_issue_jaccard"] == pytest.approx(0.98384615)
    assert treatments["single_llm/qwen"]["mean_predicted_count"] == 263.9
    o = bundle["outliers"]
    assert o["total"] == 60
    assert [o[k]["count"] for k in ("good", "uncertain", "bad")] == [26, 19, 15]
    assert o["good"]["median_Q"] == 0.75
    assert o["good"]["gt_hit_rate"] == 6 / 26
    assert o["non_good"]["gt_hit_rate"] == 1 / 34
    assert o["bad"]["gt_hits"] == o["bad_hard_fail"]["gt_hits"] == 0
    assert o["bad_hard_fail"]["count"] == 13
    telemetry = bundle["reliability"]
    assert telemetry == json.loads(
        Path("benchmarks/reliability_telemetry.json").read_text(encoding="utf8")
    )
    for formatter in (format_benchmark_markdown, format_benchmark_table):
        output = formatter(bundle)
        for metric in ("611 -> 159", "73.98%", "26.42%", "99.58%", "99.95%", "99.97%", "91.48%"):
            assert metric in output


def test_evaluation_counts_unique_cells():
    data = load_run_artifact(SHOWCASE)
    rows = data["final_problems"]
    predictions = pd.DataFrame(rows + rows)
    assert evaluate_problems_against_gt(predictions, DEFAULT_GT, data["doc_name"]) == {
        "tp": 1,
        "fp": 7,
        "fn": 74,
        "micro_precision": 1 / 8,
        "micro_recall": 1 / 75,
        "micro_f1": 2 / 83,
        "predicted_count": 8,
        "gt_positive_count": 75,
    }
    empty = evaluate_problems_against_gt(pd.DataFrame(), DEFAULT_GT, DOC)
    assert (empty["fn"], empty["micro_precision"], empty["micro_f1"]) == (11, 0, 0)
    assert not evaluate_problems_against_gt(predictions, DEFAULT_GT, "not in GT")


def test_showcase_report(tmp_path):
    target = generate_html_report(
        SHOWCASE, tmp_path / "peppol.html", DEFAULT_GT, ROOT / "benchmarks"
    )
    html = target.read_text(encoding="utf8")
    assert "R0 issues → final</small><b>8 → 8" in html
    assert "0.00% reduction · 4 → 8 above threshold" in html
    assert html.count("<section ") == 4
    assert html.count("<meter ") == 15 * 6
    assert html.count("<article data-kind=") == 8 + 15
    assert html.count("<table>") == 4
    assert "<svg" in html and "polyline" in html
    assert "Precision 12.50%" in html and "99.97%" in html
    assert 'type="search"' in html and 'data-filter="uncertain"' in html
    assert "<script src" not in html and "<link " not in html
    assert "2009 - peppol" in html and "deepseek" in html
    assert "hard_fail" not in html and "Suggested rewrite" in html


def test_issue_kpi_sources(tmp_path):
    data = load_run_artifact(SHOWCASE)
    data["round_history"][0]["n_issue_candidates"] = 12
    html = render_html_report(data, {}, ROOT / "benchmarks")
    assert "R0 issues → final</small><b>8 → 8" in html
    html = render_html_report(data, {}, tmp_path)
    assert "Roundtable pool → final</small><b>4 → 8" in html
    assert "Team issues (pool 12)" in html and "0.00% reduction" not in html
    data["treatment"] = "equal_weight_aggregation"
    assert "Team issues (pool 12)" in render_html_report(data, {}, ROOT / "benchmarks")

    data["treatment"] = "full_method"
    data["issues_r0"] = [{"item": f"R{i}", "type": "V"} for i in range(1, 10)]
    data["issues_r0"] += [{"item": "R01", "dim": "V"}, {"item": "R1", "dim": "A"}]
    html = render_html_report(data, {}, ROOT / "benchmarks")
    assert "R0 issues → final</small><b>10 → 8" in html and "20.00% reduction" in html
    data["issues_r0"] = []
    assert "No candidates" in render_html_report(data, {}, ROOT / "benchmarks")


def test_escape_snapshot_text(tmp_path):
    data = load_run_artifact(SHOWCASE)
    data["final_problems"][0]["text"] = '<script>alert("hello")</script>'
    path = tmp_path / "input.json"
    path.write_text(json.dumps(data), encoding="utf8")
    html = generate_html_report(path).read_text(encoding="utf8")
    assert "&lt;script&gt;alert" in html and "<script>alert" not in html


def test_demo_excel_and_report_cli(tmp_path):
    assert "full_method" in invoke("demo", "--out", tmp_path)
    (book,) = tmp_path.glob("*_roundtable_report.xlsx")
    data = load_run_artifact(tmp_path)
    assert data["doc_name"] == "demo_mini"
    assert data["round_history"][-1]["issue_jaccard"] == 1
    assert data["issues_r0"] and "type" in data["issues_r0"][0]
    assert len(data["weights"]) == 5
    html = generate_html_report(book, tmp_path / "regenerated.html")
    assert html.read_bytes() == (tmp_path / "report.html").read_bytes()
    assert "Weighted support" in html.read_text(encoding="utf8")
    assert (
        html.read_text(encoding="utf8").count("hard_fail")
        == sum(row["hard_fail"] for row in data["outlier_decisions"])
        > 0
    )
    target = tmp_path / "report" / "from_dir.html"
    invoke("report", tmp_path, "--out", target)
    assert target.read_bytes() == html.read_bytes()
    invoke("report", SHOWCASE, "--gt", DEFAULT_GT, "--out", target)
    assert "2009 - peppol" in target.read_text(encoding="utf8")


@pytest.mark.parametrize(
    "treatment,hits",
    [("equal_weight_aggregation", 275), ("single_llm", 55), ("full_method_mock_rt", 275)],
)
def test_offline_replay(tmp_path, treatment, hits):
    summary = invoke(
        "replay",
        "--doc",
        DOC,
        "--treatment",
        treatment,
        "--out",
        tmp_path,
        "--eval-gt",
        "--no-html",
    )
    assert not (tmp_path / "report.html").exists()
    assert f"{hits} hits, 0 misses" in summary and "GT Precision" in summary
    data = load_run_artifact(tmp_path)
    assert data["treatment"] == treatment
    if treatment == "full_method_mock_rt":
        ref = load_run_artifact(Path(f"benchmarks/showcase_runs/{DOC}.json"))
        assert len(data["round_history"]) > 1
        assert {r["rater"]: r["weight"] for r in data["weights"]} == pytest.approx(
            {r["rater"]: r["weight"] for r in ref["weights"]}, abs=1e-9, rel=0
        )
        assert [row["Q"] for row in data["outlier_quality"]] == pytest.approx(
            [row["Q"] for row in ref["outlier_quality"]]
        )
        assert "mock revisions" in summary
    elif treatment == "single_llm":
        assert data["weights"] == [{"rater": "qwen", "weight": 1}]
        assert len(data["final_problems"]) == 158
    else:
        assert len(data["final_problems"]) == 87
        assert "12.64%" in summary and "100.00%" in summary and "22.45%" in summary


def test_run_with_required_cache(tmp_path):
    summary = invoke(
        "run",
        "--req",
        f"data/requirements/{DOC}.csv",
        "--models",
        "configs/models.example.json",
        "--treatment",
        "single_llm",
        "--single-rater",
        "deepseek",
        "--require-cache",
        "--cache-dir",
        f"data/replay_cache/{DOC}.jsonl.gz",
        "--out",
        tmp_path,
        "--no-html",
    )
    assert "55 hits" in summary and "18 final problems" in summary


def test_benchmark_cli(tmp_path):
    assert "99.97%" in invoke("benchmark")
    assert invoke("benchmark", "--format", "markdown").strip() == format_benchmark_markdown(
        load_benchmark_bundle()
    )
    out = tmp_path / "bench.json"
    invoke("benchmark", "--dir", "benchmarks", "--format", "json", "--out", out)
    assert json.loads(out.read_text(encoding="utf8")) == load_benchmark_bundle()


def test_demo_with_no_issues(tmp_path):
    req = tmp_path / "clear.csv"
    req.write_text("item,text\nR1,The service shall return HTTP 200 within 2s.\n", encoding="utf8")
    invoke("demo", "--req", req, "--out", tmp_path)
    data = load_run_artifact(tmp_path)
    assert not data["final_problems"]
    assert "No candidates" in (tmp_path / "report.html").read_text(encoding="utf8")
