"""Offline workbench tests. Only the interaction test needs the UI extra."""

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from req_roundtable.analysis import load_benchmark_bundle
from req_roundtable.cli import app
from req_roundtable.ui import data

ROOT = Path(__file__).resolve().parents[1]
PEPPOL = "2009 - peppol"
pytestmark = pytest.mark.filterwarnings(
    r"ignore:datetime.datetime.utcnow\(\) is deprecated:DeprecationWarning:openpyxl\."
)


def test_ui_cli():
    runner = CliRunner()
    assert runner.invoke(app, ["ui", "--help"]).exit_code == 0
    with patch("req_roundtable.cli.find_spec", return_value=None):
        result = runner.invoke(app, ["ui"])
        assert result.exit_code == 1
        assert 'pip install -e ".[ui]"' in result.output
    with (
        patch("req_roundtable.cli.find_spec", return_value=True),
        patch("req_roundtable.cli.subprocess.run") as launch,
    ):
        launch.return_value.returncode = 0
        result = runner.invoke(app, ["ui", "--host", "localhost", "--port", "8650", "--no-browser"])
        assert result.exit_code == 0
        cmd = launch.call_args.args[0]
        assert {
            "--server.address=localhost",
            "--server.port=8650",
            "--server.headless=true",
        } <= set(cmd)
        assert Path(cmd[4]).is_file()


def test_discovery_and_chart_data():
    snapshots = data.discover_showcases(ROOT / "benchmarks")
    assert set(snapshots) == {PEPPOL, "2009 - inventory 2.0", "2003 - tachonet"}
    assert len(data.discover_documents()) == 11
    assert "demo_mini" in data.discover_documents()
    assert set(data.available_raters(PEPPOL)) == {"kimi", "deepseek", "qwen"}
    review = data.load_review(snapshots[PEPPOL])
    run = review.run
    assert len(data.issue_rows(run)) == 8
    assert data.issue_rows(run, "V", "RFC 5322")[0]["Item"] == "R49"
    assert not data.issue_rows(run, "A", "rfc 5322")
    assert review.gt["micro_precision"] == 1 / 8
    assert "Precision 12.50%" in review.html
    events = data.outlier_rows(run)
    assert len(events) == 15
    assert data.quality_scores(events[0]) == {
        "evidence": 2,
        "rewrite_exec": 1,
        "falsifiable": 0,
        "specificity": 1,
        "taxonomy_fit": 2,
        "novelty": 1,
    }
    models = data.model_rows(run)
    assert sum(r["weight"] for r in models) == pytest.approx(1)
    for decision in data.DECISIONS:
        assert len(data.outlier_rows(run, decision)) == sum(r[decision] for r in models)


def test_scorecard_data():
    bundle = load_benchmark_bundle(ROOT / "benchmarks")
    rows = data.treatment_rows(bundle)
    assert [round(r["Problems/doc"], 1) for r in rows] == [15.9, 144.8, 127.4, 136.7]
    assert [f"{r['Micro-precision']:.1%}" for r in rows] == ["26.4%", "14.3%", "12.1%", "9.9%"]
    assert [f"{r['Rate']:.2%}" for r in data.reliability_rows(bundle)] == [
        "99.95%",
        "99.58%",
        "95.65%",
        "91.48%",
        "89.71%",
        "99.97%",
    ]


@pytest.mark.parametrize("treatment", data.TREATMENTS)
def test_offline_exports(treatment, tmp_path):
    demo = treatment == "mock_demo"
    doc = "demo_mini" if demo else "2003 - tachonet"
    with patch(
        "requests.sessions.Session.request", side_effect=AssertionError("network")
    ) as network:
        review = data.run_offline(
            doc, treatment, 1, "deepseek" if treatment == "single_llm" else ""
        )
        network.assert_not_called()
    assert bool(review.gt) is not demo
    assert review.run["treatment"] == treatment
    assert review.run["round_history"][-1]["round"] <= 1
    assert review.workbook.startswith(b"PK")
    path = tmp_path / "test_roundtable_report.xlsx"
    path.write_bytes(review.workbook)
    assert data.load_review(tmp_path).html == review.html
    assert doc in review.html and "<script src" not in review.html


def test_streamlit_workbench():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "src/req_roundtable/ui/app.py"), default_timeout=40).run()
    assert not at.exception and not at.error
    assert any("4 → 8 above threshold" in block.value for block in at.markdown)
    assert len(at.tabs) == 4 and len(at.dataframe[0].value) == 8
    at.selectbox[0].select("V").run()
    assert set(at.dataframe[0].value["Dim"]) == {"V"}
    at.text_input[0].set_value("RFC 5322").run()
    assert not at.exception and len(at.dataframe[0].value) == 1
    at.radio[0].set_value("bad").run()
    assert not at.exception and len(at.selectbox[2].options) == 2
    at.sidebar.radio[0].set_value("Offline Replay / Mock Runner").run()
    at.sidebar.selectbox[0].select("demo_mini.csv").run()
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert len(at.get("download_button")) == 3
