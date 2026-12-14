"""Cross-platform entry points for offline and live requirements review."""

import json
import subprocess
import sys
from contextlib import contextmanager
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated

import typer

from .analysis import (
    DEFAULT_GT,
    evaluate_problems_against_gt,
    format_benchmark_markdown,
    format_benchmark_table,
    load_benchmark_bundle,
)
from .cache import ReplayCacheArchive
from .io_utils import load_requirements_csv
from .llm_client import MockLLMProvider, Rater
from .reporting import generate_html_report
from .roundtable import (
    DEFAULT_EPS_SCORE,
    DEFAULT_TAU_JACCARD,
    DEFAULT_THETA_RATIO,
    export_excel,
    run_roundtable,
)
from .treatments import (
    TreatmentConfig,
    load_raters_from_models_json,
    resolve_treatment_config,
    select_treatment_raters,
)

app = typer.Typer(
    add_completion=False, help="Review requirements, replay cached scores and inspect consensus."
)
REQUIREMENTS = Path("data/requirements")
Rounds = Annotated[int, typer.Option(min=0, help="Maximum discussion rounds.")]
Html = Annotated[bool, typer.Option("--html/--no-html", help="Write an offline HTML report.")]


class ReplayTreatment(str, Enum):
    equal = "equal_weight_aggregation"
    single = "single_llm"
    mock = "full_method_mock_rt"


class Format(str, Enum):
    table = "table"
    markdown = "markdown"
    json = "json"


@contextmanager
def _errors():
    try:
        yield
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _review(
    req: Path,
    out: Path,
    raters: list[Rater],
    treatment: TreatmentConfig,
    *,
    rounds: int,
    html: bool,
    mode: str,
    replay_treatment: ReplayTreatment | None = None,
    topk: int = 5,
    cache: Path | None = None,
    require_cache: bool = False,
    eval_gt: bool = False,
) -> None:
    requirements = load_requirements_csv(req)
    if requirements.empty:
        raise ValueError("The requirements CSV contains no rows.")
    result = run_roundtable(
        raters=raters,
        req_df=requirements,
        weights={},
        max_rounds=rounds,
        topk_issues=topk,
        theta=DEFAULT_THETA_RATIO,
        eps_score=DEFAULT_EPS_SCORE,
        tau_jacc=DEFAULT_TAU_JACCARD,
        out_dir=str(out),
        treatment=treatment,
        round0_cache_dir=cache or "",
        require_round0_cache=require_cache,
    )
    meta = result["run_meta"]
    meta.update(doc_name=req.stem, mode=mode)
    if replay_treatment is not None:
        meta["treatment"] = replay_treatment.value
    book = out / f"{req.stem}_roundtable_report.xlsx"
    export_excel(str(book), requirements, result["weights"], result)
    problems = result["final_problems"]
    initial = result["history"].iloc[0]["n_issue_candidates"]
    typer.echo(f"{req.stem} | {meta['treatment']} | {mode}")
    typer.echo(
        f"{len(requirements)} requirements | {initial} candidates -> {len(problems)} final problems | {result['final_round']} rounds"
    )
    typer.echo("Models: " + ", ".join(result["weights"]))
    if cache:
        typer.echo(
            f"Round-0 cache: {meta['round0_cache_hits']} hits, {meta['round0_cache_misses']} misses, {meta['round0_cache_skip_markers']} skips"
        )
    if eval_gt:
        scores = (
            evaluate_problems_against_gt(problems, DEFAULT_GT, req.stem)
            if DEFAULT_GT.exists()
            else {}
        )
        if scores:
            typer.echo(
                f"GT Precision {scores['micro_precision']:.2%} | Recall {scores['micro_recall']:.2%} | F1 {scores['micro_f1']:.2%}"
            )
        else:
            typer.echo("No ground truth available for this document.")
    typer.echo(f"Excel: {book}")
    if html:
        typer.echo(f"HTML: {generate_html_report(book)}")


@app.command()
def demo(
    req: Path = REQUIREMENTS / "demo_mini.csv",
    out: Path = Path("runs/demo"),
    rounds: Rounds = 3,
    html: Html = True,
):
    """Run five deterministic mock reviewers without API keys."""
    with _errors():
        raters = [Rater(f"mock_{i + 1}", MockLLMProvider(i)) for i in range(5)]
        _review(
            req,
            out,
            raters,
            resolve_treatment_config("full_method"),
            mode="Mock demo",
            rounds=rounds,
            html=html,
        )


@app.command()
def replay(
    doc: Annotated[str, typer.Option(help="Document stem, for example '2003 - tachonet'.")],
    treatment: ReplayTreatment = ReplayTreatment.equal,
    single_rater: str = "qwen",
    out: Path = Path("runs/replay"),
    eval_gt: bool = False,
    html: Html = True,
):
    """Use only archived Round-0 scores. Full-method revisions are simulated offline."""
    with _errors():
        if not doc or Path(doc).name != doc or "/" in doc or "\\" in doc:
            raise ValueError("Use a document name without directory components.")
        cache = Path("data/replay_cache") / f"{doc}.jsonl.gz"
        mock = treatment == ReplayTreatment.mock
        config = resolve_treatment_config("full_method" if mock else treatment.value)
        raters = [
            Rater(name, MockLLMProvider(i) if mock else None)
            for i, name in enumerate(ReplayCacheArchive(cache).raters)
        ]
        selected = select_treatment_raters(
            raters, config, single_rater if config.requires_single_rater else ""
        )
        _review(
            REQUIREMENTS / f"{doc}.csv",
            out,
            selected,
            config,
            rounds=3,
            html=html,
            mode="Cached scores + mock revisions" if mock else "Cached scores",
            replay_treatment=treatment,
            cache=cache,
            require_cache=True,
            eval_gt=eval_gt,
        )


@app.command()
def run(
    req: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    models: Path = Path("configs/models.example.json"),
    treatment: str = "full_method",
    single_rater: str = "",
    rounds: Rounds = 3,
    topk: Annotated[int, typer.Option(min=1)] = 5,
    cache_dir: Path | None = None,
    require_cache: Annotated[
        bool, typer.Option(help="Require Round-0 hits. Discussion rounds still use live APIs.")
    ] = False,
    out: Path = Path("runs/live"),
    html: Html = True,
):
    """Review a CSV with configured OpenAI-compatible models."""
    with _errors():
        if require_cache and (not cache_dir or not cache_dir.exists()):
            raise ValueError("--require-cache needs an existing --cache-dir or .jsonl.gz archive.")
        config = resolve_treatment_config(treatment)
        raters = select_treatment_raters(
            load_raters_from_models_json(str(models), allow_missing_api_keys=True),
            config,
            single_rater,
        )
        offline = require_cache and (not config.use_roundtable or rounds == 0)
        missing = [r.name for r in raters if r.provider is None]
        if missing and not offline:
            raise ValueError(
                f"Set the API key environment variables in {models} for {', '.join(missing)}."
            )
        _review(
            req,
            out,
            raters,
            config,
            mode="Cached scores" if offline else "Live run",
            rounds=rounds,
            topk=topk,
            cache=cache_dir,
            require_cache=require_cache,
            html=html,
        )


@app.command()
def benchmark(
    directory: Annotated[Path, typer.Option("--dir")] = Path("benchmarks"),
    output_format: Annotated[Format, typer.Option("--format")] = Format.table,
    out: Path | None = None,
):
    """Summarize common10_v2 and historical engineering telemetry."""
    with _errors():
        bundle = load_benchmark_bundle(directory)
        if output_format == Format.json:
            content = json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False)
        elif output_format == Format.markdown:
            content = format_benchmark_markdown(bundle)
        else:
            content = format_benchmark_table(bundle)
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(content + "\n", encoding="utf-8")
        else:
            typer.echo(content)


@app.command()
def report(
    source: Annotated[Path, typer.Argument(exists=True)],
    out: Path | None = None,
    gt: Annotated[
        Path | None, typer.Option(help="Ground truth CSV (auto-detects common10_v2).")
    ] = None,
):
    """Export a standalone HTML report from a snapshot, workbook or run directory."""
    with _errors():
        typer.echo(f"HTML: {generate_html_report(source, out, gt)}")


@app.command()
def ui(
    host: Annotated[
        str, typer.Option(help="Interface to bind. Use only on a trusted network.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8501,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not open a browser.")
    ] = False,
):
    """Explore saved reports and run offline reviews in Streamlit."""
    if find_spec("streamlit") is None or find_spec("plotly") is None:
        typer.echo(
            'The workbench requires Streamlit and Plotly. Run pip install -e ".[ui]"', err=True
        )
        raise typer.Exit(1)
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).with_name("ui") / "app.py"),
        f"--server.address={host}",
        f"--server.port={port}",
        f"--server.headless={str(no_browser).lower()}",
        "--browser.gatherUsageStats=false",
    ]
    with _errors():
        result = subprocess.run(command, check=False)
    raise typer.Exit(result.returncode)
