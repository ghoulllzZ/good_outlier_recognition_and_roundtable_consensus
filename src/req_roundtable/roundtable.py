"""Prepare candidate issues, run consensus rounds and export reports."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .dimensions import DIM_SHORT, SHORT_DIM
from .io_utils import empty_df, ensure_dir, load_requirements_csv, normalize_item
from .json_repair import validate_scoring_payload
from .llm_client import (
    MockLLMProvider,
    Rater,
    call_llm_json,
    dump_invalid_output,
    is_skippable_rater_error,
)
from .outlier import (
    DEFAULT_OUTLIER_DELTA,
    DEFAULT_TAU_BAD,
    DEFAULT_TAU_GOOD,
    OUTLIER_DECISION_COLUMNS,
    OUTLIER_EVENT_COLUMNS,
    OUTLIER_QUALITY_COLUMNS,
    build_outlier_events,
    compute_outlier_quality,
)
from .scoring import collect_initial_scoring_outputs, flatten_scoring_output, weighted_team_score
from .treatments import TreatmentConfig, resolve_treatment_config
from .weighting import (
    DEFAULT_BETA_WEIGHT,
    DEFAULT_LAMBDA_BAD,
    augment_missing_good_issue_rows,
    build_default_model_profile,
    compute_weights_from_outliers,
    normalize_weight_map,
    recalibrate_conf,
)

DEFAULT_TOPK_ISSUES = 10
DEFAULT_MAX_ROUNDS = 2

# Issue aggregation threshold: Theta = 0.6 * sum(weights); if weights normalized sum=1 -> 0.6
DEFAULT_THETA_RATIO = 0.6

# Convergence
DEFAULT_EPS_SCORE = 0.25  # score convergence epsilon
DEFAULT_TAU_JACCARD = 0.9  # issue-set convergence

Q_MAP_COLUMNS = ["rater", "item", "type", "Q"]
CANDIDATE_PAIR_COLUMNS = ["item", "type"]

TEMPERATURE_DISCUSS = 0.2

DISCUSS_SYSTEM = "你是圆桌会议中的需求质量评审专家。你将看到其他模型对若干“需要更改的需求问题(issues)”的观点。请基于证据更新你的评分、置信度和改写建议。只输出JSON。"

DISCUSS_USER_TEMPLATE = """圆桌会议第 {round_idx} 轮。下面给出 Top-{topk} 个“需要更改的 issues”（按 influence=weight×recalibrated_conf 排序）。
注意：这里不强调维度分组，你需要对每个 issue 所属条目进行整体更新（但仍需输出U/A/C/V四维度的scores/confidences与issues，其中 U=Understandable，A=Unambiguous）。

Top issues:
{issues_block}

你的任务：
1) 对每个条目，结合他人证据，更新你对该条目的 scores/confidences/rationales/suggestions；
2) 更新 issues 列表：只保留你认为“仍需要改”的维度，证据必须引用原文或他人给出的引用片段；
3) 如果你改变了观点，请说明是什么证据导致你改变，并相应调整confidence；
4) 只输出JSON，格式如下（items数组顺序任意，但必须覆盖给出的条目）：

{{
  "round": {round_idx},
  "items": [
    {{
      "item":"R1",
      "scores": {{"U": 3, "A": 3, "C": 3, "V": 3}},
      "confidences": {{"U": 0.7, "A": 0.7, "C": 0.7, "V": 0.7}},
      "rationales": {{"U":"...","A":"...","C":"...","V":"..."}},
      "suggestions": {{"U":"...","A":"...","C":"...","V":"..."}},
      "issues":[{{"type":"U|A|C|V","evidence":"...","rewrite":"..."}}]
    }}
  ]
}}
"""


def prepare_treatment_context(
    treatment: TreatmentConfig,
    req_df: pd.DataFrame,
    ratings_long: pd.DataFrame,
    issues_long: pd.DataFrame,
    raters: list[str],
    prior_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    weights = normalize_weight_map(raters, None if treatment.force_equal_weights else prior_weights)
    model_profile = build_default_model_profile(raters, weights)
    outlier_events = empty_df(OUTLIER_EVENT_COLUMNS)
    outlier_quality = empty_df(OUTLIER_QUALITY_COLUMNS)
    outlier_decisions = empty_df(OUTLIER_DECISION_COLUMNS)
    q_map = empty_df(Q_MAP_COLUMNS)
    candidate_pairs = empty_df(CANDIDATE_PAIR_COLUMNS)

    if treatment.use_outlier_pipeline:
        outlier_events = build_outlier_events(ratings_long, delta=DEFAULT_OUTLIER_DELTA)
        outlier_quality, outlier_decisions = compute_outlier_quality(
            outlier_events,
            req_df,
            issues_long,
            tau_good=DEFAULT_TAU_GOOD,
            tau_bad=DEFAULT_TAU_BAD,
        )

        if treatment.use_quality_scores and not outlier_quality.empty:
            q_map = outlier_quality[["rater", "item", "dim", "Q"]].rename(columns={"dim": "type"})

        if treatment.recompute_weights:
            weights, model_profile = compute_weights_from_outliers(
                outlier_quality,
                outlier_decisions,
                raters=raters,
                prior_weights=weights,
                lam_bad=DEFAULT_LAMBDA_BAD,
                beta=DEFAULT_BETA_WEIGHT,
            )
        else:
            model_profile = build_default_model_profile(raters, weights)

        if treatment.fixed_candidate_pairs:
            candidate_pairs = (
                (
                    outlier_decisions[outlier_decisions["decision"] == "good"][["item", "dim"]]
                    .rename(columns={"dim": "type"})
                    .drop_duplicates()
                )
                if not outlier_decisions.empty
                else empty_df(CANDIDATE_PAIR_COLUMNS)
            )
            if candidate_pairs.empty:
                candidate_pairs = (
                    issues_long[["item", "type"]].drop_duplicates()
                    if not issues_long.empty
                    else empty_df(CANDIDATE_PAIR_COLUMNS)
                )

            good_flags = (
                (
                    outlier_decisions[outlier_decisions["decision"] == "good"][
                        ["rater", "item", "dim"]
                    ].rename(columns={"dim": "type"})
                )
                if not outlier_decisions.empty
                else empty_df(["rater", "item", "type"])
            )
            issues_long = augment_missing_good_issue_rows(issues_long, good_flags, ratings_long)
            if not candidate_pairs.empty and not issues_long.empty:
                issues_long = issues_long.merge(candidate_pairs, on=["item", "type"], how="inner")

    return {
        "weights": weights,
        "model_profile": model_profile,
        "outlier_events": outlier_events,
        "outlier_quality": outlier_quality,
        "outlier_decisions": outlier_decisions,
        "candidate_pairs": candidate_pairs,
        "q_map": q_map,
        "issues_long": issues_long,
    }


def _influences(
    ratings_long: pd.DataFrame, weights: dict[str, float], q_map: pd.DataFrame | None
) -> pd.DataFrame:
    """Combine rater weight with calibrated confidence and optional argument quality."""
    # compute per-rater influence for each issue type
    conf_map = ratings_long[["rater", "item", "dim", "confidence"]].copy()
    conf_map.rename(columns={"dim": "type"}, inplace=True)
    conf_map["pc"] = conf_map["confidence"].apply(recalibrate_conf)
    conf_map["w"] = conf_map["rater"].map(weights).fillna(0.0)

    # argument-quality factor Q (default=1.0 if unknown)
    if q_map is not None and not q_map.empty:
        qm = q_map.copy()
        if "dim" in qm.columns and "type" not in qm.columns:
            qm = qm.rename(columns={"dim": "type"})
        qm = qm[["rater", "item", "type", "Q"]].drop_duplicates()
        conf_map = conf_map.merge(qm, on=["rater", "item", "type"], how="left")
        conf_map["Q"] = conf_map["Q"].fillna(1.0).astype(float)
    else:
        conf_map["Q"] = 1.0
    conf_map["influence"] = conf_map["w"] * conf_map["pc"] * conf_map["Q"]

    return conf_map


def issue_support_scores(
    issues_long: pd.DataFrame,
    ratings_long: pd.DataFrame,
    weights: dict[str, float],
    q_map: pd.DataFrame | None = None,
    flags: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    For each issue candidate (item,type): S = sum_{raters who flagged} w * recalibrated_conf(type)
    """
    conf_map = _influences(ratings_long, weights, q_map)

    # only count raters who flagged that issue
    if flags is not None and not flags.empty:
        f = flags.copy()
        if "dim" in f.columns and "type" not in f.columns:
            f = f.rename(columns={"dim": "type"})
        flagged = f[["rater", "item", "type"]].drop_duplicates()
    else:
        flagged = issues_long[["rater", "item", "type"]].drop_duplicates()

    joined = flagged.merge(
        conf_map[["rater", "item", "type", "influence"]], on=["rater", "item", "type"], how="left"
    ).fillna({"influence": 0.0})

    s = (
        joined.groupby(["item", "type"], as_index=False)["influence"]
        .sum()
        .rename(columns={"influence": "S_issue"})
    )
    s["dimension"] = s["type"].map(SHORT_DIM)
    return s.sort_values("S_issue", ascending=False).reset_index(drop=True)


def build_topk_issues_block(
    topk: pd.DataFrame,
    req_df: pd.DataFrame,
    issues_long: pd.DataFrame,
    ratings_long: pd.DataFrame,
    weights: dict[str, float],
    k: int,
    q_map: pd.DataFrame | None = None,
) -> str:
    """
    Build human-readable block for LLM prompt, sorted by S_issue desc, with per-issue supporting views ordered by influence.
    """
    req_map = dict(zip(req_df["item"], req_df["text"], strict=False))

    conf_map = _influences(ratings_long, weights, q_map)
    blocks = []
    for _, row in topk.head(k).iterrows():
        item = row["item"]
        typ = row["type"]
        S = float(row["S_issue"])

        text = req_map.get(item, "")
        # collect raters who flagged this issue
        sub_iss = issues_long[(issues_long["item"] == item) & (issues_long["type"] == typ)].copy()
        if sub_iss.empty:
            continue
        sub_iss = sub_iss.merge(
            conf_map[["rater", "item", "type", "influence"]],
            on=["rater", "item", "type"],
            how="left",
        ).fillna({"influence": 0.0})
        sub_iss = sub_iss.sort_values("influence", ascending=False)

        # attach score info for that dim

        dim_scores = ratings_long[(ratings_long["item"] == item) & (ratings_long["dim"] == typ)][
            ["rater", "score", "confidence", "rationale", "suggestion"]
        ].copy()
        # avoid cartesian product: join on (rater,item,type)
        dim_scores["item"] = item
        dim_scores["type"] = typ
        dim_scores = dim_scores.merge(
            conf_map[["rater", "item", "type", "influence"]],
            on=["rater", "item", "type"],
            how="left",
        )

        dim_scores = dim_scores.sort_values("influence", ascending=False)

        views = []
        for _, v in dim_scores.iterrows():
            views.append(
                f"- {v['rater']} | score={v['score']}, conf={v['confidence']:.2f}, infl≈{float(v['influence']):.3f}\n"
                f"  rationale: {str(v['rationale'])[:300]}\n"
                f"  suggestion: {str(v['suggestion'])[:200]}"
            )

        ev = []
        for _, it in sub_iss.iterrows():
            ev.append(
                f"- {it['rater']} infl≈{float(it['influence']):.3f}\n"
                f"  evidence: {str(it['evidence'])[:200]}\n"
                f"  rewrite: {str(it['rewrite'])[:200]}"
            )

        blocks.append(
            f"[Issue] item={item} type={typ} (dim={SHORT_DIM[typ]}) S_issue={S:.3f}\n"
            f"Requirement: {text[:600]}\n"
            f"Rater views (ordered by influence):\n" + "\n".join(views[:6]) + "\n"
            "Flagged issue details:\n" + "\n".join(ev[:6]) + "\n"
        )

    return "\n\n".join(blocks)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    uni = len(a | b)
    return inter / uni if uni else 0.0


def team_issues_set(issue_scores: pd.DataFrame, theta: float) -> set:
    s = issue_scores[issue_scores["S_issue"] >= theta][["item", "type"]]
    return set(map(tuple, s.to_records(index=False)))


def _final_problems(
    req_df: pd.DataFrame,
    final_ratings: pd.DataFrame,
    final_issues: pd.DataFrame,
    final_issue_scores: pd.DataFrame,
    weights: dict[str, float],
    theta: float,
) -> pd.DataFrame:
    """Select evidence by confidence and weight, without reapplying argument quality."""
    # produce final problems list based on issues score >= theta
    probs = final_issue_scores[final_issue_scores["S_issue"] >= theta].copy()
    probs = probs.merge(req_df, on="item", how="left")

    # pick best evidence/rewrite from highest influence supporter
    # compute supporter influences per (item,type,rater)
    conf_map = _influences(final_ratings, weights, None)

    supports = final_issues.merge(
        conf_map[["rater", "item", "type", "influence"]], on=["rater", "item", "type"], how="left"
    ).fillna({"influence": 0.0})
    supports = supports.sort_values("influence", ascending=False)

    best_rows = []
    for (item, typ), g in supports.groupby(["item", "type"]):
        g = g.sort_values("influence", ascending=False)
        top = g.iloc[0]
        # also list top supporters
        top_supporters = g.head(5)[["rater", "influence"]].to_dict("records")
        best_rows.append(
            {
                "item": item,
                "type": typ,
                "dimension": SHORT_DIM[typ],
                "best_evidence": top["evidence"],
                "best_rewrite": top["rewrite"],
                "top_supporters": json.dumps(top_supporters, ensure_ascii=False),
            }
        )
    best = pd.DataFrame(
        best_rows,
        columns=["item", "type", "dimension", "best_evidence", "best_rewrite", "top_supporters"],
    )

    if best.empty:
        probs["best_evidence"] = ""
        probs["best_rewrite"] = ""
        probs["top_supporters"] = "[]"
    else:
        probs = probs.merge(best, on=["item", "type", "dimension"], how="left")

    return probs.sort_values("S_issue", ascending=False).reset_index(drop=True)


def _discussion_round(
    raters: list[Rater],
    ratings: pd.DataFrame,
    issues: pd.DataFrame,
    discuss_items: list[str],
    issues_block: str,
    topk: int,
    round_idx: int,
    out_dir: str,
    blocked: set[str],
    raw_logs: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace reviewed rows, retaining prior rows for omissions or failed raters."""
    messages = [
        {"role": "system", "content": DISCUSS_SYSTEM},
        {
            "role": "user",
            "content": DISCUSS_USER_TEMPLATE.format(
                round_idx=round_idx, topk=topk, issues_block=issues_block
            ),
        },
    ]
    next_ratings = []
    next_issues = []
    for rater in raters:
        name = rater.name
        previous_ratings = ratings[ratings["rater"] == name]
        previous_issues = issues[issues["rater"] == name]
        response = None
        if name not in blocked:
            try:
                response = call_llm_json(
                    rater,
                    messages,
                    temperature=TEMPERATURE_DISCUSS,
                    out_dir=out_dir,
                    stage="discuss",
                    round_idx=round_idx,
                    item=",".join(discuss_items[:5]),
                )
            except RuntimeError as exc:
                if not is_skippable_rater_error(exc):
                    raise
                print(
                    f"{exc} -> keep previous state and skip future discussion rounds for this rater"
                )
                blocked.add(name)
        if response is None:
            next_ratings.append(previous_ratings)
            next_issues.append(previous_issues)
            continue

        raw_logs.append({"stage": "discuss", "round": round_idx, "rater": name, "raw": response})
        updates = {
            normalize_item(row.get("item", "")): row
            for row in response.get("items") or []
            if isinstance(row, dict)
        }
        for item in discuss_items:
            if item in updates:
                data = updates[item].copy()
                for field in ("scores", "confidences"):
                    values = data.get(field)
                    if isinstance(values, dict) and values.keys() & DIM_SHORT.keys():
                        data[field] = {DIM_SHORT[k]: v for k, v in values.items() if k in DIM_SHORT}
                try:
                    validate_scoring_payload(data, name)
                except RuntimeError as exc:
                    if not is_skippable_rater_error(exc):
                        raise
                    dump_invalid_output(out_dir, "discuss", name, item, data)
                    print(
                        f"{exc} -> keep previous state and skip future discussion rounds for this rater"
                    )
                    blocked.add(name)
                else:
                    new_ratings, new_issues = flatten_scoring_output(name, item, data)
                    next_ratings.append(new_ratings)
                    next_issues.append(new_issues)
                    continue
            next_ratings.append(previous_ratings[previous_ratings["item"] == item])
            next_issues.append(previous_issues[previous_issues["item"] == item])

        next_ratings.append(previous_ratings[~previous_ratings["item"].isin(discuss_items)])
        next_issues.append(previous_issues[~previous_issues["item"].isin(discuss_items)])

    return pd.concat(next_ratings, ignore_index=True), pd.concat(next_issues, ignore_index=True)


def run_roundtable(
    raters: list[Rater],
    req_df: pd.DataFrame,
    weights: dict[str, float],
    max_rounds: int,
    topk_issues: int,
    theta: float,
    eps_score: float,
    tau_jacc: float,
    out_dir: str,
    treatment: TreatmentConfig,
    round0_cache_dir: str | Path = "",
    require_round0_cache: bool = False,
) -> dict[str, Any]:
    """
    Return final tables and history. Only discussion treatments call raters after Round 0.
    """
    if not treatment.use_roundtable:
        max_rounds = 0
    ensure_dir(out_dir)

    blocked_discussion_raters = set()
    initial = collect_initial_scoring_outputs(
        raters=raters,
        req_df=req_df,
        out_dir=out_dir,
        round0_cache_dir=round0_cache_dir,
        require_round0_cache=require_round0_cache,
    )
    ratings_long = initial["ratings_long"]
    issues_long = initial["issues_long"]
    raw_logs = initial["raw_logs"]
    active_raters = initial["active_raters"]
    disabled_scoring_raters = initial["disabled_scoring_raters"]
    round0_cache_stats = initial["round0_cache_stats"]

    prep = prepare_treatment_context(
        treatment=treatment,
        req_df=req_df,
        ratings_long=ratings_long,
        issues_long=issues_long,
        raters=[r.name for r in active_raters],
        prior_weights=weights,
    )
    weights = prep["weights"]
    model_profile = prep["model_profile"]
    outlier_events = prep["outlier_events"]
    outlier_quality = prep["outlier_quality"]
    outlier_decisions = prep["outlier_decisions"]
    candidate_pairs = prep["candidate_pairs"]
    q_map = prep["q_map"]
    issues_long = prep["issues_long"]

    # store round 0
    ratings_by_round = {0: ratings_long.copy()}
    issues_by_round = {0: issues_long.copy()}
    issue_scores_by_round = {}
    team_scores_by_round = {}

    # round history
    hist = []

    prev_team_scores = None
    prev_issue_set = None

    # ---------------- iterations
    for t in range(0, max_rounds + 1):
        cur_ratings = ratings_by_round[t]
        cur_issues = issues_by_round[t]

        # compute issue scores and team scores
        issue_scores = issue_support_scores(cur_issues, cur_ratings, weights, q_map=q_map)
        team_scores = weighted_team_score(cur_ratings, weights)

        issue_scores_by_round[t] = issue_scores
        team_scores_by_round[t] = team_scores

        cur_issue_set = team_issues_set(issue_scores, theta)

        # convergence check (skip at t=0)
        score_converged = False
        issue_converged = False
        max_score_diff = None
        jacc = None

        if prev_team_scores is not None:
            merged = team_scores.merge(
                prev_team_scores, on=["item", "dim"], how="inner", suffixes=("_cur", "_prev")
            )
            diffs = (merged["team_score_cur"] - merged["team_score_prev"]).abs()
            max_score_diff = float(diffs.max()) if not diffs.empty else 0.0
            score_converged = max_score_diff <= eps_score

        if prev_issue_set is not None:
            jacc = jaccard(cur_issue_set, prev_issue_set)
            issue_converged = jacc >= tau_jacc

        hist.append(
            {
                "round": t,
                "n_issue_candidates": int(len(issue_scores)),
                "n_team_issues_ge_theta": int(sum(issue_scores["S_issue"] >= theta))
                if len(issue_scores)
                else 0,
                "score_converged": bool(score_converged),
                "issue_converged": bool(issue_converged),
                "max_score_diff": max_score_diff,
                "issue_jaccard": jacc,
            }
        )

        # stop if any (after at least 1 iteration computed)
        if t > 0 and (score_converged or issue_converged):
            break
        if t == max_rounds:
            break

        # choose topK issue candidates to discuss (any flagged issue, ranked by S_issue)
        topk = issue_scores.head(topk_issues).copy()
        if topk.empty:
            break

        issues_block = build_topk_issues_block(
            topk, req_df, cur_issues, cur_ratings, weights, k=topk_issues, q_map=q_map
        )
        # in discussion: each rater updates only the involved items
        discuss_items = sorted(set(topk["item"].tolist()))
        ratings_by_round[t + 1], issues_by_round[t + 1] = _discussion_round(
            active_raters,
            cur_ratings,
            cur_issues,
            discuss_items,
            issues_block,
            topk_issues,
            t + 1,
            out_dir,
            blocked_discussion_raters,
            raw_logs,
        )

        # keep only fixed candidates in issues table
        if (
            treatment.fixed_candidate_pairs
            and not candidate_pairs.empty
            and not issues_by_round[t + 1].empty
        ):
            issues_by_round[t + 1] = issues_by_round[t + 1].merge(
                candidate_pairs, on=["item", "type"], how="inner"
            )
        prev_team_scores = team_scores
        prev_issue_set = cur_issue_set

    # choose final round
    final_round = max(ratings_by_round.keys())
    final_ratings = ratings_by_round[final_round]
    final_issues = issues_by_round[final_round]
    final_issue_scores = issue_scores_by_round[final_round]

    problems = _final_problems(
        req_df, final_ratings, final_issues, final_issue_scores, weights, theta
    )

    # Also save a run summary (do NOT overwrite call_llm_json()'s raw_logs.jsonl)
    with open(os.path.join(out_dir, "run_summary.jsonl"), "w", encoding="utf-8") as f:
        for rec in raw_logs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "treatment": treatment.key,
        "treatment_label": treatment.label,
        "final_round": final_round,
        "weights": weights,
        "model_profile": model_profile,
        "outlier_events": outlier_events,
        "outlier_quality": outlier_quality,
        "outlier_decisions": outlier_decisions,
        "candidate_pairs": candidate_pairs,
        "q_map": q_map,
        "ratings_by_round": ratings_by_round,
        "issues_by_round": issues_by_round,
        "issue_scores_by_round": issue_scores_by_round,
        "team_scores_by_round": team_scores_by_round,
        "history": pd.DataFrame(hist),
        "final_problems": problems,
        "run_meta": {
            "treatment": treatment.key,
            "treatment_label": treatment.label,
            "treatment_config": json.dumps(asdict(treatment), ensure_ascii=False),
            "active_raters": json.dumps([r.name for r in active_raters], ensure_ascii=False),
            "disabled_scoring_raters": json.dumps(
                sorted(disabled_scoring_raters), ensure_ascii=False
            ),
            "blocked_discussion_raters": json.dumps(
                sorted(blocked_discussion_raters), ensure_ascii=False
            ),
            "round0_cache_dir": str(round0_cache_dir or ""),
            "round0_require_cache": bool(require_round0_cache),
            "round0_cache_hits": int(round0_cache_stats["hits"]),
            "round0_cache_misses": int(round0_cache_stats["misses"]),
            "round0_cache_skip_markers": int(round0_cache_stats["skip_markers"]),
            "max_rounds": int(max_rounds),
            "theta": float(theta),
        },
    }


def export_excel(
    out_xlsx: str, req_df: pd.DataFrame, weights: dict[str, float], result: dict[str, Any]
) -> None:
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        req_df.to_excel(writer, sheet_name="requirements", index=False)

        if "run_meta" in result and isinstance(result["run_meta"], dict):
            meta_df = pd.DataFrame(
                [{"key": k, "value": v} for k, v in result["run_meta"].items()],
                columns=["key", "value"],
            )
            meta_df.to_excel(writer, sheet_name="run_meta", index=False)

        wdf = pd.DataFrame(
            {"rater": list(weights.keys()), "weight": list(weights.values())}
        ).sort_values("weight", ascending=False)
        wdf.to_excel(writer, sheet_name="weights", index=False)

        hist = result["history"]
        hist.to_excel(writer, sheet_name="round_history", index=False)

        for key, sheet in (
            ("model_profile", "model_profile"),
            ("outlier_events", "outlier_events"),
            ("outlier_quality", "outlier_quality"),
            ("outlier_decisions", "outlier_decisions"),
            ("candidate_pairs", "candidates"),
        ):
            if isinstance(result.get(key), pd.DataFrame):
                result[key].to_excel(writer, sheet_name=sheet, index=False)

        for table in ("ratings", "issues", "issue_scores", "team_scores"):
            for t, df in result[f"{table}_by_round"].items():
                df.to_excel(writer, sheet_name=f"{table}_r{t}", index=False)

        # final problems
        result["final_problems"].to_excel(writer, sheet_name="final_problems", index=False)


def run_mock_demo(
    requirements_csv: str | Path | None = None,
    out_dir: str | Path = "runs/mock_demo",
    *,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> dict[str, Any]:
    """Run the full method without a network connection and return tables plus excel_path."""
    if requirements_csv is None:
        requirements_csv = Path(__file__).resolve().parents[2] / "data/requirements/demo_mini.csv"
    requirements = load_requirements_csv(str(requirements_csv))
    raters = [Rater(f"mock_{idx + 1}", MockLLMProvider(idx)) for idx in range(5)]
    result = run_roundtable(
        raters=raters,
        req_df=requirements,
        weights={},
        max_rounds=max_rounds,
        topk_issues=DEFAULT_TOPK_ISSUES,
        theta=DEFAULT_THETA_RATIO,
        eps_score=DEFAULT_EPS_SCORE,
        tau_jacc=DEFAULT_TAU_JACCARD,
        out_dir=str(out_dir),
        treatment=resolve_treatment_config("full_method"),
    )
    excel_path = Path(out_dir) / "roundtable_report.xlsx"
    export_excel(str(excel_path), requirements, result["weights"], result)
    result["excel_path"] = excel_path
    return result
