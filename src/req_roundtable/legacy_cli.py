"""Original argparse interface for roundtable_req_reconcile.py."""

import argparse

from .io_utils import load_requirements_csv
from .roundtable import (
    DEFAULT_EPS_SCORE,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_TAU_JACCARD,
    DEFAULT_THETA_RATIO,
    DEFAULT_TOPK_ISSUES,
    export_excel,
    run_roundtable,
)
from .treatments import (
    load_raters_from_models_json,
    resolve_treatment_config,
    select_treatment_raters,
)
from .weighting import compute_weights_from_analyze_report, load_weights_csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requirements", required=True, help="requirements.csv with columns item,text")
    ap.add_argument("--models", required=True, help="models.json (OpenAI-compatible endpoints)")
    ap.add_argument("--out", default="roundtable_report.xlsx", help="output Excel file")
    ap.add_argument("--out_dir", default="roundtable_logs", help="output directory for logs")
    ap.add_argument(
        "--treatment",
        default="full_method",
        help="experimental condition: single_llm | equal_weight_aggregation | roundtable_no_weighting | full_method_equal_weights | full_method",
    )
    ap.add_argument(
        "--single_rater",
        default="",
        help="required with --treatment single_llm when models.json contains multiple raters",
    )
    ap.add_argument(
        "--round0_cache_dir",
        default="",
        help="directory or .jsonl.gz archive for per-rater round-0 scoring cache",
    )
    ap.add_argument(
        "--require_round0_cache",
        action="store_true",
        help="fail instead of calling APIs when a round-0 cache entry is missing",
    )
    ap.add_argument(
        "--topk", type=int, default=DEFAULT_TOPK_ISSUES, help="top-K issues to discuss each round"
    )
    ap.add_argument("--rounds", type=int, default=DEFAULT_MAX_ROUNDS, help="max rounds")
    ap.add_argument(
        "--theta_ratio", type=float, default=DEFAULT_THETA_RATIO, help="Theta ratio * sum(weights)"
    )

    # convergence
    ap.add_argument(
        "--eps_score", type=float, default=DEFAULT_EPS_SCORE, help="score convergence epsilon"
    )
    ap.add_argument(
        "--tau_jacc",
        type=float,
        default=DEFAULT_TAU_JACCARD,
        help="issue-set convergence Jaccard threshold",
    )

    # weights sources
    ap.add_argument("--weights_csv", default="", help="optional weights.csv (rater,weight)")
    ap.add_argument(
        "--analyze_xlsx",
        default="",
        help="optional llm_rating_report.xlsx from analyze_llm_likert_scores",
    )
    ap.add_argument("--model_labels", default="", help="optional model_labels.csv")
    ap.add_argument("--hotcell_labels", default="", help="optional hotcell_labels.csv")

    args = ap.parse_args()

    treatment = resolve_treatment_config(args.treatment)
    req_df = load_requirements_csv(args.requirements)
    allow_missing_api_keys = bool(args.require_round0_cache) and (
        not treatment.use_roundtable or args.rounds == 0
    )
    raters = select_treatment_raters(
        load_raters_from_models_json(args.models, allow_missing_api_keys=allow_missing_api_keys),
        treatment=treatment,
        single_rater=args.single_rater,
    )
    rater_names = [r.name for r in raters]

    if treatment.force_equal_weights:
        weights = {r: 1.0 / len(rater_names) for r in rater_names}
    elif args.weights_csv:
        weights = load_weights_csv(args.weights_csv)
    elif args.analyze_xlsx:
        # optional: reuse prior analysis as a fixed prior; run_roundtable will blend it with current-document evidence
        weights = compute_weights_from_analyze_report(
            report_xlsx=args.analyze_xlsx,
            raters=rater_names,
            model_labels_csv=args.model_labels if args.model_labels else None,
            hotcell_labels_csv=args.hotcell_labels if args.hotcell_labels else None,
        )
    else:
        weights = {r: 1.0 / len(rater_names) for r in rater_names}

    # normalize weights over present raters
    wsum = sum(weights.get(r, 0.0) for r in rater_names)
    if wsum <= 0:
        raise ValueError("weights sum <=0 over configured raters")
    weights = {r: weights.get(r, 0.0) / wsum for r in rater_names}

    theta = float(args.theta_ratio) * sum(weights.values())  # if normalized -> theta_ratio
    effective_rounds = int(args.rounds) if treatment.use_roundtable else 0
    print(f"Treatment: {treatment.label} ({treatment.key})")
    print(f"Raters: {', '.join(rater_names)}")
    if args.round0_cache_dir:
        print(f"Round-0 cache: {args.round0_cache_dir}")
        print(f"Require cache: {bool(args.require_round0_cache)}")

    result = run_roundtable(
        raters=raters,
        req_df=req_df,
        weights=weights,
        max_rounds=effective_rounds,
        topk_issues=int(args.topk),
        theta=theta,
        eps_score=float(args.eps_score),
        tau_jacc=float(args.tau_jacc),
        out_dir=args.out_dir,
        treatment=treatment,
        round0_cache_dir=args.round0_cache_dir,
        require_round0_cache=bool(args.require_round0_cache),
    )

    export_excel(args.out, req_df, result.get("weights", weights), result)
    print(f"Saved Excel: {args.out}")
    print(f"Saved logs: {args.out_dir}/raw_logs.jsonl")
    print("Final problems (top 10):")
    print(
        result["final_problems"][["item", "type", "dimension", "S_issue"]]
        .head(10)
        .to_string(index=False)
    )
