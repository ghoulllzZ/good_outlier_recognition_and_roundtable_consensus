# ReqRoundtable · Multi-Agent Requirements Review and Roundtable Evaluation

**[简体中文](README.md) | English**

[![CI](https://github.com/ghoulllzZ/good_outlier_recognition_and_roundtable_consensus/actions/workflows/ci.yml/badge.svg)](https://github.com/ghoulllzZ/good_outlier_recognition_and_roundtable_consensus/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-04765f)](LICENSE)
[![Multi-LLM Roundtable · 5 Heterogeneous LLMs · U/A/C/V](https://img.shields.io/badge/Multi--LLM%20Roundtable-5%20Heterogeneous%20LLMs%20%C2%B7%20U%2FA%2FC%2FV-102941)](configs/models.example.json)

Independent model reviewers discuss disagreements and produce a shortlist that lets a human reviewer trace each finding to the source text, supporting models and a suggested rewrite.

![Precision and review volume across four treatments, with ground-truth hits by outlier class](docs/assets/treatment_comparison.png)

## Why keep a minority opinion?

Suppose only one reviewer notices that “respond promptly” has no testable time limit. A majority vote could discard that finding. Accepting a broad range of alerts also carries a cost. Across ten documents, the single-model family averaged 127.44 findings per document, Qwen averaged 263.90 and equal-weight aggregation averaged 144.80. The **127–264** range describes those baselines. The benchmark has no separate majority-vote treatment.

The **full method** scores arguments on six dimensions, profiles each model and updates confidence through a five-step roundtable. In the historical benchmark, **611 unique Round-0 candidates became 159 final findings, a 73.98% reduction**. The resulting list averaged 15.90 findings per document. Mean document-level Micro-Precision rose from 14.32% with equal weights to **26.42%**, with a **28.39%** median. Issue sets converged on **100%** of documents in **2.9 rounds** on average. Mean Jaccard similarity between the last two sets was **0.9838**.

> **Use this workflow for precision-oriented triage before human review.** The reduction measures list length. It does not measure how many false positives were removed. Compared with equal weighting, [mean Macro-Recall](benchmarks/common10_v2/rq3_strict4_treatment_summary.csv) fell from 40.77% to 13.54% and mean Macro-F1 from 11.53% to 7.11%. Keep the equal-weight results available for a second pass when missing defects is costly.

## 10-second quickstart · No API keys

Use Python 3.10+ from the repository root. Once dependencies are installed, the demo, replay, benchmark and report commands work offline.

```bash
pip install -e .
req-roundtable demo
```

Open `runs/demo/report.html`. Five deterministic `MockLLMProvider` reviewers exercise the five-step discussion loop and export an Excel workbook alongside the report.

```bash
req-roundtable replay --doc "2003 - tachonet" --treatment equal_weight_aggregation --eval-gt
req-roundtable benchmark --format markdown
req-roundtable report "benchmarks/showcase_runs/2009 - peppol.json" --out runs/peppol.html
```

Tachonet loads real Round-0 scores from five models directly from [`data/replay_cache/*.jsonl.gz`](data/replay_cache/). Across 55 requirements the replay records **275 hits and 0 misses**. Equal weighting returns 87 findings with 12.64% precision, 100.00% recall and 22.45% F1 against ground truth (GT).

```bash
pip install -e ".[ui,dev]" && req-roundtable ui
```

The workbench listens on `127.0.0.1:8501` by default. In Windows PowerShell 5.1, run the two commands separated by `&&` on separate lines.

## Seven-stage architecture

![Overall seven-stage workflow of the outlier-aware consensus framework](docs/assets/fig1_overall_workflow.png)

<details>
<summary>Expand engineering dataflow and baseline branches (Mermaid)</summary>

```mermaid
flowchart TD
    A["1 · Read requirements CSV (item, text) and model settings"] --> B["2 · Independent R0 reviews or cached scores (U/A/C/V)"]
    B --> C["3 · Repair JSON, validate and flatten scores"]
    C --> D["4 · Screen median deviations and score six aspects of Q"]
    D --> E["5 · Build model profiles, static weights and candidate pool"]
    E --> F["6 · Aggregate support, discuss Top-K and revise confidence"]
    F -->|"Continue discussion"| F
    F -->|"Converged or stopped"| G["7 · Findings, GT evaluation, Excel, HTML and Streamlit"]
    C -->|"Single model or equal aggregation"| G
```

</details>

### Four engineering decisions

1. **Configure and isolate reviewers per case.** The OpenAI-compatible client sets a minimum request interval, timeout and retry budget per model. HTTP 429 handling honors `Retry-After` when available. Otherwise, rate limits and read timeouts use capped exponential backoff with jitter. The R0 cache stores successful responses and failure markers. A skippable scoring failure disables the reviewer for that document and removes its earlier scores. Discussion failures preserve the previous state.
2. **Validate structured reviews.** Each reviewer scores understandability (U), unambiguity (A), correctness (C) and verifiability (V) on a 1–5 Likert scale with 0–1 confidence, rationales, evidence and rewrites. Local JSON extraction and repair precede a model-assisted repair attempt. Runtime validation checks all four score and confidence fields. Strict Pydantic schemas are available separately. `raw_logs.jsonl` distinguishes `raw` and `fixed` responses and their parse outcomes.
3. **Assess the argument and profile its author separately.** Scores at least two points from the group median for a requirement and dimension trigger screening. Rules score evidence, actionable rewrites, falsifiability, specificity, taxonomy fit and novelty from 0 to 2 each. Their sum divided by 12 gives `Q`. Zero evidence, rewrite quality or taxonomy fit triggers `hard_fail`. A hard fail or `Q ≤ 0.30` yields `bad`. Among the remaining events, `Q ≥ 0.60` yields `good` and the rest are `uncertain`. Profiles combine good and bad outlier signals with prior weights to fix reviewer weights for the document. The full method locks the pool to `good` pairs when available, falling back to all flagged pairs.
4. **Update confidence in five steps.** ① Use vectorized pandas operations, joins and grouping to sum `weight × calibrated confidence × Q` over supporters, with missing Q set to 1. ② Rank by support and assemble evidence for the top K. ③ Ask reviewers to update only the affected items. ④ Recompute support within the fixed pool and retain findings at or above 0.60. ⑤ Check for convergence at Jaccard ≥ 0.90 or maximum team score change ≤ 0.25. Exhausting candidates or the round budget also stops the loop. HTML and Streamlit share report metrics and expose the round history.

## Inspect the evidence

![Historical parsing, repair, request, cache and retry metrics](docs/assets/reliability_scorecard.png)

![Peppol report with threshold counts, original requirements, evidence and rewrites](docs/assets/report_preview.png)

Search the Peppol report for `RFC 5322` to inspect the verifiability finding on R49. The proposed email format and response time still need stakeholder approval. Peppol had eight [R0 candidates](benchmarks/common10_v2/rq3_full_method_issue_pool_vs_final.csv) and eight final findings. The count meeting the support threshold rose from four to eight.

Install Microsoft Edge and run the following to reproduce all three images. The [generator](tools/generate_showcase_assets.py) captures the report with headless Edge. Set `EDGE_BIN` if the executable is in a nonstandard location.

```bash
pip install -e ".[dev]"
req-roundtable report "benchmarks/showcase_runs/2009 - peppol.json" --out runs/peppol.html
python -m tools.generate_showcase_assets
```

## Benchmark and reliability

The four tables below match `req-roundtable benchmark --format markdown` row for row. The command reads [common10_v2](benchmarks/common10_v2/) and [historical telemetry](benchmarks/reliability_telemetry.json) without calling a model.

### Scope and candidates

| Docs | Requirements | Units | Positives | Rate | Candidates -> final | Reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 978 | 3,912 | 240 | 6.13% | 611 -> 159 | 73.98% |

One unit is a requirement–dimension pair. The 611 candidates are the sum of unique pairs per document after the full method constructs its R0 pool. Multiple reviewers can flag the same pair.

### Document-level metrics

| Treatment | Micro-P mean | Micro-P median | Macro-F1 | Problems/doc | Issue convergence | Rounds | Final Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| equal_weight_aggregation | 14.32% | 11.97% | 11.53% | 144.80 | - | - | - |
| roundtable_no_weighting | 9.86% | 8.17% | 9.68% | 136.70 | 90.00% | 2.3 | 0.9002 |
| single_llm_family_mean | 12.10% | 10.67% | 9.60% | 127.44 | - | - | - |
| full_method | 26.42% | 28.39% | 7.11% | 15.90 | 100.00% | 2.9 | 0.9838 |
| single_llm/deepseek | 14.65% | 13.33% | 8.70% | 30.60 | - | - | - |
| single_llm/glm5 | 10.36% | 10.34% | 11.70% | 171.00 | - | - | - |
| single_llm/kimi | 9.72% | 8.42% | 8.86% | 158.80 | - | - | - |
| single_llm/openai_gpt | 17.50% | 11.61% | 7.65% | 12.90 | - | - | - |
| single_llm/qwen | 8.27% | 7.08% | 11.09% | 263.90 | - | - | - |

Micro-Precision pools dimensions within each document before taking the mean and median across documents. Macro-F1, findings per document, rounds and final Jaccard are means. Issue-set convergence measures similarity across consecutive rounds. Scores may still differ and converged findings may be incorrect.

### Outliers (60 events)

| Decision | GT hits | Hit rate | Median Q |
| --- | --- | --- | --- |
| Good | 6/26 | 23.08% | 0.7500 |
| Uncertain | 1/19 | 5.26% | 0.4167 |
| Bad | 0/15 | 0.00% | 0.2500 |
| Non-good | 1/34 | 2.94% | 0.3750 |
| Bad with hard fail | 0/13 | 0.00% | 0.2500 |

`Non-good` combines `uncertain` and `bad`. All `bad` events had **0/15** GT hits. The `hard_fail` subset had **0/13**. These groups overlap.

### Reliability across all historical runs

| Metric | Count | Rate |
| --- | --- | --- |
| Online completion | 5,900/5,925 | 99.58% |
| Retry recovery | 218/243 | 89.71% |
| Direct parse | 5,916/5,941 | 99.58% |
| Auto-repair | 22/23 | 95.65% |
| Parse success | 5,938/5,941 | 99.95% |
| Recorded outcome coverage | 5,939/5,941 | 99.97% |
| Round-0 cache hits | 15,411/16,847 | 91.48% |

Telemetry includes runs outside the ten-document benchmark. **Parse success of 99.95%** (5,938/5,941) counts 5,916 direct and 22 repaired parses. **Recorded outcome coverage of 99.97%** (5,939/5,941) also counts one returned repair that failed to parse. Two read timeouts produced no repair response.

## CLI reference

| Command | Purpose and options |
| --- | --- |
| `demo` | Run mock reviewers on `--req` with optional `--out`, `--rounds` and `--no-html`. |
| `replay` | Select an archive with `--doc`. Use `--treatment` with `equal_weight_aggregation`, `single_llm` (optional `--single-rater`) or `full_method_mock_rt`. Add `--eval-gt` for metrics. |
| `run` | Review `--req` using `--models` and a treatment. Set `--topk`, `--rounds`, `--cache-dir` and `--require-cache` as needed. |
| `benchmark` | Read `--dir` and choose `table`, `markdown` or `json` with `--format`. Save with `--out`. |
| `report` | Export standalone HTML from a JSON snapshot, Excel workbook or directory containing one report workbook. Accepts `--gt` and `--out`. |
| `ui` | Explore snapshots, filter issues and outliers, run offline reviews and download reports. Supports `--host`, `--port` and `--no-browser`. |

## Configure five live models

Set the keys in your process environment using the [environment template](.env.example). The CLI reads environment variables and does not load `.env` automatically. The [model configuration](configs/models.example.json) references variable names only. Adjust model IDs and endpoints to match your access. The following command sends requirements to providers and may incur charges.

| Rater | Model ID | `api_key_env` |
| --- | --- | --- |
| deepseek | `deepseek-reasoner` | `DEEPSEEK_API_KEY` |
| qwen | `qwen-plus` | `DASHSCOPE_API_KEY` |
| openai_gpt | `gpt-5.1` | `OPENAI_API_KEY` |
| kimi | `kimi-k2-0905-preview` | `MOONSHOT_API_KEY` |
| glm5 | `glm-4.7` | `ZHIPU_API_KEY` |

```bash
req-roundtable run --req data/requirements/demo_mini.csv --models configs/models.example.json --treatment full_method --rounds 3 --topk 5 --cache-dir runs/cache/demo_mini --out runs/live
```

`run` also supports `single_llm`, `equal_weight_aggregation`, `roundtable_no_weighting` and `full_method_equal_weights`. The cache key uses reviewer alias and item ID. Use a fresh cache directory when changing documents, models or prompts. `--require-cache` covers R0 only. Live discussion rounds still call provider APIs.

## Modules and directories

| [Core package](src/req_roundtable/) | Responsibility |
| --- | --- |
| [cli.py](src/req_roundtable/cli.py) | Six Typer commands and run artifacts |
| [treatments.py](src/req_roundtable/treatments.py) | Treatment switches, model settings and reviewer selection |
| [dimensions.py](src/req_roundtable/dimensions.py) | U/A/C/V names and aliases |
| [io_utils.py](src/req_roundtable/io_utils.py) | CSV loading and ID normalization |
| [llm_client.py](src/req_roundtable/llm_client.py) | Compatible client, mock provider, throttling and retries |
| [json_repair.py](src/req_roundtable/json_repair.py) | JSON extraction, repair and validation contracts |
| [cache.py](src/req_roundtable/cache.py) | R0 archive index, failure markers and log backfill |
| [scoring.py](src/req_roundtable/scoring.py) | Reviewer prompts, long-form records and team scores |
| [outlier.py](src/req_roundtable/outlier.py) | Median deviation, six-component Q and outlier decisions |
| [weighting.py](src/req_roundtable/weighting.py) | Model profiles, static weights and confidence calibration |
| [roundtable.py](src/req_roundtable/roundtable.py) | Candidate pool, support, scheduling, convergence and Excel export |
| [analysis.py](src/req_roundtable/analysis.py) | Benchmark summaries and deduplicated ground-truth evaluation |
| [reporting.py](src/req_roundtable/reporting.py) | Workbook and snapshot loading, KPIs and standalone HTML |
| [ui/app.py](src/req_roundtable/ui/app.py) | Streamlit workbench and interactive charts |
| [ui/data.py](src/req_roundtable/ui/data.py) | Snapshot discovery, offline execution and downloads |
| [legacy_cli.py](src/req_roundtable/legacy_cli.py) | Legacy arguments and execution entry point |
| [Compatibility scripts](scripts/roundtable/) | Existing [review](scripts/roundtable/roundtable_req_reconcile.py) and [cache backfill](scripts/roundtable/backfill_round0_cache.py) entry points. |

```text
src/req_roundtable/    Review engine, CLI, HTML template and UI
configs/               Model configuration example
data/                  Requirements, ground truth and compressed R0 archives
benchmarks/            Aggregate results, telemetry and three report snapshots
scripts/roundtable/    Compatibility interfaces
tools/  docs/assets/   Figure generator and images
tests/  .github/       Regression tests and CI
runs/                  Local output ignored by Git
```

## Parity and CI

```bash
pip install -e ".[ui,dev]"
python -m pytest -q
ruff check src scripts tests tools
```

[Parity tests](tests/test_parity_regression.py) check R0 outlier events, quality, decisions and profiles column by column against Tachonet and Inventory 2.0 snapshots with an absolute float tolerance of `1e-9`. Single-model and equal-weight expectations are computed independently from cached responses. [CI](.github/workflows/ci.yml) runs Ruff, pytest and four offline CLI smoke commands on Ubuntu with Python 3.10, 3.11 and 3.12. Installing UI dependencies also enables the local Streamlit interaction test.

**Reproduction scope.** `full_method_mock_rt` combines real R0 scores with simulated revisions. The benchmark preserves historical runs. For example, recomputing `2010 - fishing` from the current archive yields six R0 candidates while the historical table records seven. Inspect saved discussion trajectories in the [report snapshots](benchmarks/showcase_runs/).

## License

The code is available under the [MIT License](LICENSE).
