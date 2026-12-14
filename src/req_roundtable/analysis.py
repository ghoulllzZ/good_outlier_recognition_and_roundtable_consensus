"""Read published aggregates and evaluate unique (requirement, dimension) predictions."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import pandas as pd

from .io_utils import normalize_item

DEFAULT_GT = Path("data/ground_truth/final_ground_truth_common10_v2.csv")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _treatments(root: Path) -> dict:
    precision = {
        row["treatment_key"]: row
        for row in _rows(root / "supplement/B_precision_treatment_summary.csv")
    }
    convergence = {row["treatment_key"]: row for row in _rows(root / "rq3_convergence_summary.csv")}
    treatments = {}
    for row in _rows(root / "rq3_strict4_treatment_summary.csv"):
        key = row["treatment_key"]
        p = precision[key]
        c = convergence.get(key, {})
        treatments[key] = {
            "mean_micro_precision": float(p["mean_micro_precision"]),
            "median_micro_precision": float(p["median_micro_precision"]),
            "mean_macro_f1": float(row["mean_macro_f1"]),
            "mean_predicted_count": float(row["mean_predicted_count"]),
            **{
                metric: float(c[metric]) if c else None
                for metric in (
                    "issue_converged_rate",
                    "mean_rounds_executed",
                    "mean_last_issue_jaccard",
                )
            },
        }

    # The supplement reports the family mean. Compute each model's precision
    # per document before aggregating, so large documents carry no extra weight.
    by_model = defaultdict(list)
    for row in _rows(root / "doc_level_metrics_all_reports.csv"):
        if row["treatment_key"] == "single_llm":
            by_model[row["single_rater"]].append(row)
    for model, rows in sorted(by_model.items()):
        values = [int(r["tp_total"]) / (int(r["predicted_count"]) or 1) for r in rows]
        treatments[f"single_llm/{model}"] = {
            "mean_micro_precision": mean(values),
            "median_micro_precision": median(values),
            "mean_macro_f1": mean(float(r["macro_f1"]) for r in rows),
            "mean_predicted_count": mean(int(r["predicted_count"]) for r in rows),
            "issue_converged_rate": None,
            "mean_rounds_executed": None,
            "mean_last_issue_jaccard": None,
        }
    return treatments


def _outliers(root: Path) -> dict:
    events = _rows(root / "supplement/A_outlier_events_with_gt.csv")
    groups = {
        key: [r for r in events if r["decision"] == key] for key in ("good", "uncertain", "bad")
    }
    groups["non_good"] = groups["uncertain"] + groups["bad"]
    groups["bad_hard_fail"] = [r for r in groups["bad"] if r["hard_fail"].lower() == "true"]
    result = {"total": len(events)}
    for key, rows in groups.items():
        hits = sum(int(r["gt"]) for r in rows)
        result[key] = {
            "count": len(rows),
            "gt_hits": hits,
            "gt_hit_rate": hits / len(rows) if rows else None,
            "median_Q": median(float(r["Q"]) for r in rows) if rows else None,
        }
    return result


def load_benchmark_bundle(bench_root: Path = Path("benchmarks")) -> dict:
    root = Path(bench_root) / "common10_v2"
    docs = _rows(root / "gt10_by_doc.csv")
    units = sum(int(r["n_units"]) for r in docs)
    positives = sum(int(r["positive_count"]) for r in docs)
    pool = _rows(root / "rq3_full_method_issue_pool_vs_final.csv")
    initial = sum(int(r["issues_r0_count"]) for r in pool)
    final = sum(int(r["final_problem_count"]) for r in pool)
    return {
        "scope": {
            "documents": len(docs),
            "requirements": sum(int(r["n_requirements"]) for r in docs),
            "units": units,
            "positives": positives,
            "positive_rate": positives / units,
        },
        "treatments": _treatments(root),
        "candidates": {"initial": initial, "final": final, "reduction": 1 - final / initial},
        "outliers": _outliers(root),
        "reliability": json.loads(
            (root.parent / "reliability_telemetry.json").read_text(encoding="utf-8-sig")
        ),
    }


def evaluate_problems_against_gt(
    final_problems_df: pd.DataFrame, gt_csv: Path, doc_name: str
) -> dict:
    """Return {} for an unannotated document. Empty predictions have zero precision."""
    gt = pd.read_csv(gt_csv, usecols=["doc_id", "item_id", "defect_type", "final_label"])
    doc = doc_name.removesuffix(".csv").strip().casefold()
    gt = gt[gt.doc_id.str.strip().str.casefold() == doc]
    if gt.empty:
        return {}
    positives = {
        (normalize_item(r.item_id), r.defect_type.strip().upper())
        for r in gt.itertuples()
        if int(r.final_label) == 1
    }
    predictions = set()
    if not final_problems_df.empty:
        dim = "type" if "type" in final_problems_df else "dim"
        predictions = {
            (normalize_item(item), str(kind).strip().upper())
            for item, kind in final_problems_df[["item", dim]].itertuples(index=False)
        }
    tp = len(positives & predictions)
    fp, fn = len(predictions) - tp, len(positives) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": tp / len(predictions) if predictions else 0.0,
        "micro_recall": tp / len(positives) if positives else 0.0,
        "micro_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "predicted_count": len(predictions),
        "gt_positive_count": len(positives),
    }


def _fmt(value, spec=".2%"):
    return "-" if value is None else format(value, spec)


def benchmark_sections(bundle: dict):
    """Share formatted rows across terminal, Markdown and offline HTML."""
    s, c = bundle["scope"], bundle["candidates"]
    yield (
        "common10_v2",
        [
            [
                "Docs",
                "Requirements",
                "Units",
                "Positives",
                "Rate",
                "Candidates -> final",
                "Reduction",
            ],
            [
                str(s["documents"]),
                f"{s['requirements']:,}",
                f"{s['units']:,}",
                str(s["positives"]),
                _fmt(s["positive_rate"]),
                f"{c['initial']} -> {c['final']}",
                _fmt(c["reduction"]),
            ],
        ],
    )
    rows = [
        [
            "Treatment",
            "Micro-P mean",
            "Micro-P median",
            "Macro-F1",
            "Problems/doc",
            "Issue convergence",
            "Rounds",
            "Final Jaccard",
        ]
    ]
    for key, r in bundle["treatments"].items():
        rows.append(
            [
                key,
                _fmt(r["mean_micro_precision"]),
                _fmt(r["median_micro_precision"]),
                _fmt(r["mean_macro_f1"]),
                _fmt(r["mean_predicted_count"], ".2f"),
                _fmt(r["issue_converged_rate"]),
                _fmt(r["mean_rounds_executed"], ".1f"),
                _fmt(r["mean_last_issue_jaccard"], ".4f"),
            ]
        )
    yield "Document-level metrics", rows
    o = bundle["outliers"]
    rows = [["Decision", "GT hits", "Hit rate", "Median Q"]]
    for key, label in (
        ("good", "Good"),
        ("uncertain", "Uncertain"),
        ("bad", "Bad"),
        ("non_good", "Non-good"),
        ("bad_hard_fail", "Bad with hard fail"),
    ):
        r = o[key]
        rows.append(
            [
                label,
                f"{r['gt_hits']}/{r['count']}",
                _fmt(r["gt_hit_rate"]),
                _fmt(r["median_Q"], ".4f"),
            ]
        )
    yield f"Outliers ({o['total']} events)", rows
    t = bundle["reliability"]
    online, retry = t["online_calls"], t["exceptions_and_retries"]
    parse, cache = t["json_parsing"], t["round0_cache"]
    coverage = parse["raw_responses"] - parse["no_repair_response_after_raw"]
    rows = [["Metric", "Count", "Rate"]]
    for label, count, total, rate in (
        (
            "Online completion",
            online["successful_units"],
            online["units"],
            online["completion_pct"],
        ),
        ("Retry recovery", retry["recovered_units"], retry["retried_units"], retry["recovery_pct"]),
        (
            "Direct parse",
            parse["direct_successes"],
            parse["raw_responses"],
            parse["direct_success_pct"],
        ),
        (
            "Auto-repair",
            parse["auto_repair_recovered"],
            parse["auto_repair_triggered"],
            parse["auto_repair_recovery_pct"],
        ),
        (
            "Parse success",
            parse["overall_successes"],
            parse["raw_responses"],
            parse["overall_success_pct"],
        ),
        (
            "Recorded outcome coverage",
            coverage,
            parse["raw_responses"],
            parse["outcome_coverage_pct"],
        ),
        (
            "Round-0 cache hits",
            cache["cache_hits"],
            cache["comparison_tasks"],
            cache["cache_hit_pct"],
        ),
    ):
        rows.append([label, f"{count:,}/{total:,}", f"{rate:.2f}%"])
    yield "Reliability (all historical runs)", rows


def _format(bundle: dict, markdown: bool) -> str:
    sections = []
    for title, rows in benchmark_sections(bundle):
        if markdown:
            lines = ["## " + title, ""]
            rows.insert(1, ["---"] * len(rows[0]))
            lines.extend("| " + " | ".join(row) + " |" for row in rows)
        else:
            lines = [title]
            widths = [max(map(len, col)) for col in zip(*rows, strict=True)]
            for row in rows:
                lines.append(
                    "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
                )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def format_benchmark_markdown(bundle: dict) -> str:
    return _format(bundle, True)


def format_benchmark_table(bundle: dict) -> str:
    return _format(bundle, False)
