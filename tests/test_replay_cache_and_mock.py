import gzip
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from openpyxl import load_workbook

from req_roundtable import (
    MockLLMProvider,
    Rater,
    ReplayCacheArchive,
    RoundtableRevisionSchema,
    ScoringPayloadSchema,
    collect_initial_scoring_outputs,
    extract_replay_cache_to_dir,
    load_replay_cache_index,
    load_requirements_csv,
    run_mock_demo,
)
from req_roundtable.cache import load_round0_cache_entry
from req_roundtable.scoring import compute_consensus_stats, mark_hot_cells, score_requirement

DATA = Path(__file__).resolve().parents[1] / "data"
ARCHIVE = DATA / "replay_cache/2003 - tachonet.jsonl.gz"


def test_archive_matches_directory(tmp_path):
    index = load_replay_cache_index(ARCHIVE)
    assert len(index) == 275
    archive = ReplayCacheArchive(ARCHIVE)
    assert archive.raters == ["deepseek", "glm5", "kimi", "openai_gpt", "qwen"]
    assert archive.lookup("deepseek", "R1") == ("hit", index["deepseek", "R1"]["payload"])
    assert archive.lookup("unknown", "R1") == ("miss", None)
    unpacked = extract_replay_cache_to_dir(ARCHIVE, tmp_path / "cache")
    assert len(list(unpacked.rglob("*.json"))) == len(index)
    assert load_round0_cache_entry(unpacked, "deepseek", "R1") == archive.lookup("deepseek", "R1")
    requirements = load_requirements_csv(DATA / "requirements/2003 - tachonet.csv").head(3)
    raters = [Rater(name, None) for name in archive.raters]
    compressed, classic = [
        collect_initial_scoring_outputs(raters, requirements, str(tmp_path), cache, True)
        for cache in (ARCHIVE, unpacked)
    ]
    assert compressed["round0_cache_stats"]["hits"] == 15
    assert compressed["raw_logs"] == classic["raw_logs"]
    for table in ["ratings_long", "issues_long"]:
        pd.testing.assert_frame_equal(compressed[table], classic[table])
    stats = compute_consensus_stats(compressed["ratings_long"])
    assert len(stats) == 12
    hot = mark_hot_cells(compressed["ratings_long"]).set_index(["item", "dim"])
    assert hot.loc[("R1", "C"), "is_hot"]


def test_archive_error_marker_and_safe_extraction(tmp_path):
    row = {
        "rel_path": "../ignore-me.json",
        "rater": "disabled",
        "item": "R1",
        "kind": "error",
        "content": {"error": "429"},
    }
    archive = tmp_path / "partial.jsonl.gz"
    with gzip.open(archive, "wt", encoding="utf8") as stream:
        stream.write(json.dumps(row) + "\n")
    original = archive.read_bytes()
    directory = extract_replay_cache_to_dir(archive, tmp_path / "dir")
    assert not (tmp_path / "ignore-me.json").exists()
    for path in [archive, directory]:
        assert load_round0_cache_entry(path, "disabled", "R1") == ("skip", {"error": "429"})
    requirements = pd.DataFrame([{"item": "R1", "text": "Save new objects."}])
    raters = [Rater("disabled", None), Rater("active", MockLLMProvider())]
    with pytest.raises(RuntimeError, match="Missing round-0 cache"):
        collect_initial_scoring_outputs(raters, requirements, str(tmp_path), archive, True)
    result = collect_initial_scoring_outputs(raters, requirements, str(tmp_path), archive, False)
    assert result["disabled_scoring_raters"] == {"disabled"}
    assert result["round0_cache_stats"]["skip_markers"] == 1
    assert result["round0_cache_stats"]["misses"] == 1
    assert archive.read_bytes() == original


def test_archive_invalid_record_reports_line(tmp_path):
    path = tmp_path / "bad.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf8") as stream:
        stream.write("\n{}\n")
    with pytest.raises(ValueError, match=r"bad.jsonl.gz:2"):
        load_replay_cache_index(path)


def test_mock_is_deterministic():
    rater = Rater("local", MockLLMProvider())
    inputs = rater, "R1", "Users may add new objects."
    first = score_requirement(*inputs)
    assert first == score_requirement(*inputs)
    assert ScoringPayloadSchema.model_validate(first).issues[0].evidence == "new objects"


# openpyxl 3.1.2 uses utcnow() for document metadata on Python 3.12.
@pytest.mark.filterwarnings(
    r"ignore:datetime.datetime.utcnow\(\) is deprecated:DeprecationWarning:openpyxl\."
)
def test_full_demo_converges_and_exports(tmp_path):
    with patch("requests.sessions.Session.request", side_effect=AssertionError("network access")):
        result = run_mock_demo(DATA / "requirements/demo_mini.csv", tmp_path)
    assert result["treatment"] == "full_method"
    assert result["final_round"] == 2
    history = result["history"]
    assert list(history["round"]) == [0, 1, 2]
    assert history.iloc[1]["max_score_diff"] > 0.25
    assert history.iloc[-1]["score_converged"] and history.iloc[-1]["issue_converged"]
    assert history.iloc[-1]["issue_jaccard"] == 1
    assert set(result["outlier_decisions"]["decision"]) == {"good", "bad"}
    assert result["outlier_decisions"]["hard_fail"].any()
    assert len(result["model_profile"]) == len(result["weights"]) == 5
    assert sum(result["weights"].values()) == pytest.approx(1)
    assert result["weights"]["mock_1"] > result["weights"]["mock_2"]
    problems = result["final_problems"]
    assert not problems.empty and not result["outlier_events"].empty
    for problem in problems.itertuples():
        assert problem.best_evidence and problem.best_evidence in problem.text
        assert "shall" in problem.best_rewrite
    records = (tmp_path / "run_summary.jsonl").read_text(encoding="utf8").splitlines()
    revisions = [row["raw"] for row in map(json.loads, records) if row["stage"] == "discuss"]
    assert len(revisions) == 10
    assert {RoundtableRevisionSchema.model_validate(r).round for r in revisions} == {1, 2}
    with result["excel_path"].open("rb") as stream:
        workbook = load_workbook(stream, read_only=True)
        try:
            assert {"weights", "outlier_events", "model_profile", "ratings_r2"} <= set(
                workbook.sheetnames
            )
            assert workbook["final_problems"].max_row == len(problems) + 1
            assert workbook["round_history"].max_row == 4
        finally:
            workbook.close()


def test_legacy_cli_replays_full_round_zero_and_backfills(tmp_path, monkeypatch):
    scripts = DATA.parent / "scripts/roundtable"
    script = scripts / "roundtable_req_reconcile.py"
    logs = tmp_path / "source/tachonet/logs"
    config = tmp_path / "models.json"
    config.write_text(
        json.dumps(
            {
                "raters": [
                    {"name": name, "base_url": "https://example.invalid", "model": name}
                    for name in ReplayCacheArchive(ARCHIVE).raters
                ]
            }
        ),
        encoding="utf8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--models",
            str(config),
            "--requirements",
            str(DATA / "requirements/2003 - tachonet.csv"),
            "--out_dir",
            str(logs),
            "--rounds",
            "0",
            "--treatment",
            "full_method",
            "--require_round0_cache",
            "--round0_cache_dir",
            str(ARCHIVE),
        ],
    )
    with patch("req_roundtable.legacy_cli.export_excel") as export:
        legacy = runpy.run_path(str(script), run_name="__main__")
    assert legacy["_append_jsonl"] is legacy["append_jsonl"]
    assert export.call_count == 1
    assert export.call_args.args[3]["run_meta"]["round0_cache_hits"] == 275
    # Backfill expects both logs. Cache-only runs have no live requests to log.
    (logs / "raw_logs.jsonl").touch()
    dest = tmp_path / "backfill"
    script = scripts / "backfill_round0_cache.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--source_root",
            str(tmp_path / "source"),
            "--cache_root",
            str(dest),
            "--case",
            "tachonet",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    assert len(list(dest.rglob("*.json"))) == 275
    assert load_round0_cache_entry(dest / "tachonet", "kimi", "R2") == load_round0_cache_entry(
        ARCHIVE, "kimi", "R2"
    )
