"""Build a self-contained review document from a published snapshot or an Excel run."""

import csv
import json
from collections import Counter
from html import escape
from pathlib import Path
from string import Template

import pandas as pd

from .analysis import (
    DEFAULT_GT,
    benchmark_sections,
    evaluate_problems_against_gt,
    load_benchmark_bundle,
)
from .io_utils import normalize_item

SHEETS = (
    "requirements",
    "final_problems",
    "round_history",
    "outlier_events",
    "outlier_quality",
    "outlier_decisions",
    "model_profile",
    "weights",
)
QUALITY = (
    "E_evidence",
    "R_rewrite_exec",
    "F_falsifiable",
    "S_specificity",
    "T_taxonomy_fit",
    "D_novelty",
)


def _source_file(source: Path) -> Path:
    path = Path(source)
    if path.is_dir():
        matches = [p for p in path.glob("*roundtable_report.xlsx") if not p.name.startswith("~$")]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one roundtable workbook in {path}, found {len(matches)}. Specify the workbook path."
            )
        return matches[0]
    return path


def load_run_artifact(source: Path) -> dict:
    path = _source_file(source)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        data.setdefault("treatment", "full_method")
    elif path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            data = {}
            for name in (*SHEETS, "issues_r0"):
                if name in book.sheetnames:
                    rows = book[name].values
                    columns = next(rows, ())
                    data[name] = [dict(zip(columns, row, strict=True)) for row in rows]
            meta = dict(book["run_meta"].values) if "run_meta" in book.sheetnames else {}
            data["doc_name"] = meta.get("doc_name") or path.stem.removesuffix("_roundtable_report")
            data["treatment"] = meta.get("treatment", "Unknown treatment")
            data["mode"] = meta.get("mode", "")
        finally:
            book.close()
    else:
        raise ValueError("Choose a showcase JSON snapshot, .xlsx workbook or run directory.")
    if not data.get("round_history") or "requirements" not in data or "final_problems" not in data:
        raise ValueError(f"{path} does not contain a roundtable run.")
    data.setdefault("doc_name", path.stem)
    for key in SHEETS:
        data.setdefault(key, [])
    return data


def _text(value) -> str:
    return escape(str(value)) if value is not None and value != "" else "—"


def _issue(row: dict) -> str:
    supporters = row.get("top_supporters") or []
    if isinstance(supporters, str):
        supporters = json.loads(supporters)
    models = " · ".join(_text(s["rater"]) for s in supporters) or "—"
    text = _text(row.get("text"))
    excerpt = text
    if len(text) > 320:
        excerpt = f"<details><summary>{_text(row['text'][:260])}…</summary>{text}</details>"
    return f"""<article data-kind="{_text(row["type"])}">
    <div class="identity"><strong>{_text(row["item"])}</strong>
    <span class="pill">{_text(row["type"])} · {_text(row["dimension"])}</span>
    <span class="support">Weighted support <b>{row["S_issue"]:.3f}</b></span></div>
    <div class="requirement">{excerpt}</div>
    <div class="notes"><div><h3>Evidence</h3>{_text(row.get("best_evidence"))}</div>
    <div class="proposal"><h3>Suggested rewrite</h3>{_text(row.get("best_rewrite"))}</div></div>
    <footer>Supporting models &nbsp; {models}</footer></article>"""


def merged_outliers(data: dict) -> list[dict]:
    """Join event evidence, quality scores and decisions by reviewer and requirement cell."""
    merged = {}
    for table in ("outlier_events", "outlier_quality", "outlier_decisions"):
        for row in data[table]:
            key = row["rater"], row["item"], row["dim"]
            merged.setdefault(key, {}).update(row)
    return list(merged.values())


def _outlier_cards(data: dict) -> str:
    cards = []
    for r in merged_outliers(data):
        rater, item, dim = r["rater"], r["item"], r["dim"]
        bars = "".join(
            f'<label>{k[2:].replace("_", " ")} <meter min="0" max="2" value="{int(r[k])}"></meter> {int(r[k])}/2</label>'
            for k in QUALITY
        )
        fail = '<span class="pill bad">hard_fail</span>' if r["hard_fail"] else ""
        decision = _text(r["decision"])
        cards.append(f"""<article data-kind="{decision}">
        <div class="identity"><strong>{_text(item)} · {_text(dim)}</strong> {_text(rater)}
        <span class="pill {decision}">{decision}</span>{fail}
        <span class="support">Score <b>{r["score"]:g}</b> / median {r["baseline_median"]:g} &nbsp; Q <b>{r["Q"]:.3f}</b></span></div>
        <div class="bars">{bars}</div><div class="notes">
        <div><h3>Rationale</h3>{_text(r.get("rationale"))}</div>
        <div class="proposal"><h3>Suggested rewrite</h3>{_text(r.get("suggestion"))}</div></div></article>""")
    return "".join(cards)


def _trajectory(history: list) -> str:
    # Two aligned plots keep counts and ratios on independent scales.
    width = max(500, 96 * len(history))
    step = (width - 120) / max(1, len(history) - 1)
    xs = [60 + i * step if len(history) > 1 else width / 2 for i in range(len(history))]
    parts = [
        f'<svg viewBox="0 0 {width} 310" style="min-width:{width}px" role="img" aria-label="Team issues and Jaccard by round">'
    ]
    for key, title, base, maximum, spec, color in (
        (
            "n_team_issues_ge_theta",
            "Issues meeting threshold",
            130,
            max(1, max(r["n_team_issues_ge_theta"] for r in history)),
            "g",
            "#305e95",
        ),
        ("issue_jaccard", "Jaccard with previous round", 265, 1, ".3f", "#04765f"),
    ):
        parts.append(f'<text x="12" y="{base - 108}" font-weight="600">{title}</text>')
        parts.append(f'<path d="M16 {base} H{width - 16}" stroke="#d4dfea"/>')
        points = [
            (x, base - 10 - 64 * r[key] / maximum, r[key])
            for x, r in zip(xs, history, strict=True)
            if r[key] is not None
        ]
        coords = " ".join(f"{x},{y}" for x, y, _ in points)
        if points:
            parts.append(
                f'<polyline points="{coords}" stroke="{color}" stroke-width="3" fill="none"/>'
            )
        for x, y, v in points:
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/><text x="{x}" y="{y - 13}" text-anchor="middle">{v:{spec}}</text>'
            )
    for x, row in zip(xs, history, strict=True):
        parts.append(f'<text x="{x}" y="295" text-anchor="middle">Round {int(row["round"])}</text>')
    return "".join(parts) + "</svg>"


def _weights(data: dict) -> str:
    counts = Counter((r["rater"], r["decision"]) for r in data["outlier_decisions"])
    parts = []
    for row in data["weights"] or data["model_profile"]:
        name, weight = row["rater"], row["weight"]
        parts.append(f"""<div class="weight"><strong>{_text(name)}</strong> <b>{weight:.2%}</b>
        <svg viewBox="0 0 400 8" aria-hidden="true"><rect width="400" height="8" rx="4" fill="#e3ebef"/>
        <rect width="{weight * 400}" height="8" rx="4" fill="#04765f"/></svg>
        {counts[name, "good"]} good · {counts[name, "bad"]} bad · {counts[name, "uncertain"]} uncertain</div>""")
    return "".join(parts)


def _tables(root: Path) -> str:
    parts = []
    for title, rows in benchmark_sections(load_benchmark_bundle(root)):
        parts.append(f'<article><h2>{_text(title)}</h2><div class="scroll"><table>')
        for i, row in enumerate(rows):
            tag = "th" if i == 0 else "td"
            cells = "".join(f"<{tag}>{_text(value)}</{tag}>" for value in row)
            parts.append(f"<tr>{cells}</tr>")
        parts.append("</table></div></article>")
    return "".join(parts)


def _filters(kinds: list[str], search: bool = False) -> str:
    buttons = "".join(f'<button data-filter="{k}" aria-pressed="false">{k}</button>' for k in kinds)
    field = (
        '<input type="search" aria-label="Search issues" placeholder="Search issues or models">'
        if search
        else ""
    )
    return f'<div class="filters"><button data-filter="" aria-pressed="true">All</button>{buttons}{field}<output aria-live="polite"></output></div>'


def generate_html_report(
    source: Path,
    out_html: Path | None = None,
    gt_csv: Path | None = None,
    bench_root: Path | None = None,
) -> Path:
    path = _source_file(source)
    data = load_run_artifact(path)
    gt = {}
    if gt_csv is not None or DEFAULT_GT.is_file():
        gt = evaluate_problems_against_gt(
            pd.DataFrame(data["final_problems"]), gt_csv or DEFAULT_GT, data["doc_name"]
        )
    root = path.parent.parent if path.parent.name == "showcase_runs" else Path("benchmarks")
    if not (root / "common10_v2").is_dir():
        root = Path("benchmarks")
    html = render_html_report(data, gt, bench_root or root)
    target = Path(out_html) if out_html else path.with_name("report.html")
    if target.resolve() == path.resolve():
        raise ValueError("Choose an output path different from the source.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def _r0_count(data: dict, bench_root: Path) -> int | None:
    """An empty issues sheet is a measured zero. A missing sheet needs another source."""
    if "issues_r0" in data:
        # Workbook issue rows use type, while dimension-level records use dim.
        return len(
            {
                (normalize_item(row["item"]), str(row.get("dim") or row["type"]).strip().upper())
                for row in data["issues_r0"]
            }
        )

    pool = bench_root / "common10_v2" / "rq3_full_method_issue_pool_vs_final.csv"
    if data["treatment"] == "full_method" and pool.is_file():
        with pool.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["doc_id"] != data["doc_name"]:
                    continue
                if int(row["final_problem_count"]) == len(data["final_problems"]):
                    return int(row["issues_r0_count"])
    return None


def issue_kpi(data: dict, bench_root: Path) -> tuple[str, int, str]:
    """Return the label, starting count and context for both report headers."""
    first = data["round_history"][0]
    team = int(first["n_team_issues_ge_theta"])
    final = len(data["final_problems"])
    initial = _r0_count(data, bench_root)
    if initial is None:
        pool = int(first["n_issue_candidates"])
        return "Roundtable pool → final", team, f"Team issues (pool {pool})"
    if initial == 0:
        return "R0 issues → final", 0, "No candidates"
    change = (initial - final) / initial
    detail = f"{change:.2%} reduction" if change >= 0 else f"{-change:.2%} increase"
    if team != initial:
        detail += f" · {team} → {final} above threshold"
    return "R0 issues → final", initial, detail


def render_html_report(data: dict, gt: dict, bench_root: Path) -> str:
    """Render an already loaded run without writing to its source directory."""
    doc = data["doc_name"]
    issues = data["final_problems"]
    history = data["round_history"]
    last = history[-1]
    issue_label, initial, issue_detail = issue_kpi(data, bench_root)
    counts = Counter(r["decision"] for r in data["outlier_decisions"])
    status = "Round 0 only"
    if last["round"]:
        status = (
            "Converged" if last["issue_converged"] or last["score_converged"] else "Not converged"
        )
    jaccard = last.get("issue_jaccard")
    gt_badge = ""
    if gt:
        gt_badge = f"""<div class="gt">GT · Precision {gt["micro_precision"]:.2%} &nbsp; Recall {gt["micro_recall"]:.2%} &nbsp; F1 {gt["micro_f1"]:.2%}</div>"""
    tables = (
        _tables(bench_root)
        if (bench_root / "common10_v2").is_dir()
        else "<p>Benchmark artifacts unavailable for this export.</p>"
    )
    template = Template(Path(__file__).with_name("report.html").read_text(encoding="utf-8"))
    return template.substitute(
        doc=_text(doc),
        treatment=_text(data["treatment"]),
        mode=escape(data.get("mode") or ""),
        requirements=len(data["requirements"]),
        initial=initial,
        final=len(issues),
        issue_label=issue_label,
        issue_detail=issue_detail,
        status=status,
        rounds=int(last["round"]),
        jaccard="—" if jaccard is None else f"{jaccard:.4f}",
        good=counts["good"],
        bad=counts["bad"],
        uncertain=counts["uncertain"],
        gt=gt_badge,
        issue_filters=_filters(list("UACV"), search=True),
        issues="".join(map(_issue, issues)),
        outlier_filters=_filters(["good", "bad", "uncertain"]),
        outliers=_outlier_cards(data),
        trajectory=_trajectory(history),
        weights=_weights(data),
        tables=tables,
    )
