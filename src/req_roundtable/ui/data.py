"""Workbench inputs, offline execution and chart data, independent of UI packages."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from req_roundtable.analysis import DEFAULT_GT, evaluate_problems_against_gt
from req_roundtable.cache import ReplayCacheArchive
from req_roundtable.io_utils import load_requirements_csv
from req_roundtable.llm_client import MockLLMProvider, Rater
from req_roundtable.reporting import QUALITY, load_run_artifact, merged_outliers, render_html_report
from req_roundtable.roundtable import (
    DEFAULT_EPS_SCORE,
    DEFAULT_TAU_JACCARD,
    DEFAULT_THETA_RATIO,
    export_excel,
    run_roundtable,
)
from req_roundtable.treatments import resolve_treatment_config, select_treatment_raters

ROOT = (
    Path.cwd() if Path("benchmarks/common10_v2").is_dir() else Path(__file__).resolve().parents[3]
)
BENCHMARKS = ROOT / "benchmarks"
DATA = ROOT / "data"
TREATMENTS = ("full_method_mock_rt", "equal_weight_aggregation", "single_llm", "mock_demo")
COMPARISONS = {
    "full_method": "Full Method",
    "equal_weight_aggregation": "Equal-Weight",
    "single_llm_family_mean": "Single-LLM Mean",
    "roundtable_no_weighting": "Unweighted Roundtable",
}
DECISIONS = ("good", "uncertain", "bad")


@dataclass
class Review:
    run: dict
    gt: dict
    html: str
    workbook: bytes | None = None


def discover_showcases(root: Path = BENCHMARKS) -> dict[str, Path]:
    paths = (root / "showcase_runs").glob("*.json")
    return {p.stem: p for p in sorted(paths, reverse=True)}


def discover_documents(root: Path = DATA) -> list[str]:
    return [
        p.stem
        for p in sorted((root / "requirements").glob("*.csv"))
        if p.stem == "demo_mini" or (root / "replay_cache" / f"{p.stem}.jsonl.gz").is_file()
    ]


def replay_archive(doc: str) -> Path:
    return DATA / "replay_cache" / f"{doc}.jsonl.gz"


def available_raters(doc: str) -> list[str]:
    """A skip marker disqualifies the entire rater in the scoring pipeline."""
    archive = ReplayCacheArchive(replay_archive(doc))
    skipped = {name for (name, _), record in archive.index.items() if "payload" not in record}
    return [name for name in archive.raters if name not in skipped]


def load_review(source: Path) -> Review:
    run = load_run_artifact(source)
    gt_path = ROOT / DEFAULT_GT
    gt = (
        evaluate_problems_against_gt(pd.DataFrame(run["final_problems"]), gt_path, run["doc_name"])
        if gt_path.is_file()
        else {}
    )
    return Review(run, gt, render_html_report(run, gt, BENCHMARKS))


def run_offline(doc: str, treatment: str, rounds: int, single_rater: str = "") -> Review:
    """Keep exports in memory after the temporary logs and workbook are removed."""
    if doc not in discover_documents() or treatment not in TREATMENTS or not 1 <= rounds <= 5:
        raise ValueError("Choose a listed document, offline treatment and 1–5 rounds.")
    demo = treatment == "mock_demo"
    if doc == "demo_mini" and not demo:
        raise ValueError("The mini demo has no archived scores. Choose mock_demo.")
    mock_rt = treatment == "full_method_mock_rt"
    config = resolve_treatment_config("full_method" if demo or mock_rt else treatment)
    cache = "" if demo else replay_archive(doc)
    names = [f"mock_{i + 1}" for i in range(5)] if demo else ReplayCacheArchive(cache).raters
    raters = [
        Rater(name, MockLLMProvider(i) if config.use_roundtable else None)
        for i, name in enumerate(names)
    ]
    raters = select_treatment_raters(raters, config, single_rater)
    requirements = load_requirements_csv(DATA / "requirements" / f"{doc}.csv")
    with TemporaryDirectory(prefix="roundtable-") as tmp:
        result = run_roundtable(
            raters=raters,
            req_df=requirements,
            weights={},
            max_rounds=rounds,
            topk_issues=5,
            theta=DEFAULT_THETA_RATIO,
            eps_score=DEFAULT_EPS_SCORE,
            tau_jacc=DEFAULT_TAU_JACCARD,
            out_dir=tmp,
            treatment=config,
            round0_cache_dir=cache,
            require_round0_cache=not demo,
        )
        mode = (
            "Mock demo"
            if demo
            else "Cached scores + mock revisions"
            if mock_rt
            else "Cached scores"
        )
        result["run_meta"].update(doc_name=doc, treatment=treatment, mode=mode)
        book = Path(tmp) / f"{doc}_roundtable_report.xlsx"
        export_excel(str(book), requirements, result["weights"], result)
        review = load_review(book)
        review.workbook = book.read_bytes()
        return review


def issue_rows(run: dict, dimension: str = "ALL", keyword: str = "") -> list[dict]:
    query = keyword.strip().casefold()
    rows = []
    for issue in run["final_problems"]:
        if dimension != "ALL" and issue["type"] != dimension:
            continue
        supporters = issue.get("top_supporters") or []
        if isinstance(supporters, str):
            supporters = json.loads(supporters)
        row = {
            "Item": issue["item"],
            "Dim": issue["type"],
            "Support": issue["S_issue"],
            "Requirement": issue.get("text") or "",
            "Models": ", ".join(s["rater"] for s in supporters),
            "Evidence": issue.get("best_evidence") or "",
            "Suggested rewrite": issue.get("best_rewrite") or "",
        }
        if not query or any(query in str(v).casefold() for v in row.values()):
            rows.append(row)
    return rows


def outlier_rows(run: dict, decision: str = "ALL") -> list[dict]:
    return [
        event
        for event in merged_outliers(run)
        if decision == "ALL" or event["decision"] == decision
    ]


def quality_scores(event: dict) -> dict[str, int]:
    return {key[2:]: int(event[key]) for key in QUALITY}


def model_rows(run: dict) -> list[dict]:
    counts = Counter((r["rater"], r["decision"]) for r in run["outlier_decisions"])
    return [
        {
            "rater": r["rater"],
            "weight": r["weight"],
            **{d: counts[r["rater"], d] for d in DECISIONS},
        }
        for r in run["weights"] or run["model_profile"]
    ]


def treatment_rows(bundle: dict) -> list[dict]:
    return [
        {
            "Treatment": label,
            "Micro-precision": bundle["treatments"][key]["mean_micro_precision"],
            "Problems/doc": bundle["treatments"][key]["mean_predicted_count"],
        }
        for key, label in COMPARISONS.items()
    ]


def reliability_rows(bundle: dict) -> list[dict]:
    telemetry = bundle["reliability"]
    parse, calls = telemetry["json_parsing"], telemetry["online_calls"]
    cache, retry = telemetry["round0_cache"], telemetry["exceptions_and_retries"]
    raw = parse["raw_responses"]
    return [
        {"Metric": name, "Rate": hits / total, "Count": f"{hits:,}/{total:,}"}
        for name, hits, total in (
            ("JSON Parse Success", parse["overall_successes"], raw),
            ("Online Call Completion", calls["successful_units"], calls["units"]),
            ("JSON Auto-Repair", parse["auto_repair_recovered"], parse["auto_repair_triggered"]),
            ("Round-0 Cache Hit Rate", cache["cache_hits"], cache["comparison_tasks"]),
            ("Retry Recovery", retry["recovered_units"], retry["retried_units"]),
            ("Outcome Coverage", raw - parse["no_repair_response_after_raw"], raw),
        )
    ]
