"""Likert scoring, Round-0 collection and team statistics."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cache import (
    ReplayCacheArchive,
    load_round0_cache_entry,
    save_round0_cache_error,
    save_round0_cache_payload,
)
from .dimensions import INPUT_DIM_ALIASES, SHORT_DIM
from .io_utils import ensure_dir, normalize_item
from .json_repair import validate_scoring_payload
from .llm_client import Rater, call_llm_json, dump_invalid_output, is_skippable_rater_error
from .weighting import recalibrate_conf

# Thresholds for cells with high disagreement.
HOTCELL_RULES = {
    "range_ge": 2.0,
    "iqr_ge": 1.0,
    "abs_delta_ge": 2.0,
}

TEMPERATURE_SCORE = 0.2

SCORING_SYSTEM = "你是严谨的需求质量评审专家（软件需求工程方向）。必须引用需求原文片段作为证据，改写必须可执行、原子、可测试。只输出JSON。"

SCORING_USER_TEMPLATE = """你将对下面这条需求进行质量评审（Likert 1-5，5为最好），并输出需要修改的问题清单（issues）。
taxonomy固定为四类：Understandable(U)、Unambiguous(A)、Correctness(C)、Verifiable(V)。

要求：
1) 每个维度给出 score(1-5) 与 confidence(0-1)；
    - 注意：必须输出“具体数值”，严禁写成 1-5 / 0-1 这种范围表达（那不是合法JSON）；
2) rationale 必须包含“证据片段”（引用原文中的关键短语/句子）并解释为何影响该维度；
3) suggestion 必须给出“可直接替换的改写文本”（更原子、可测试、无歧义），若你认为无需修改该维度，可给出 minimal suggestion（例如“保持不变”）；
4) issues：只列出你认为“需要改”的维度（taxonomy=U/A/C/V），每条包含 type、evidence、rewrite。
5) 只输出JSON，不要输出其他文本。
6)在任何字符串值中不得出现未转义的 ASCII 双引号 "；如需引用请使用中文引号“”或单引号''，或写成 \\\"。

需求条目：{item}
需求文本：{text}

输出JSON schema：
{{
  "item": "{item}",
  "scores": {{"U": 3, "A": 3, "C": 3, "V": 3}},
  "confidences": {{"U": 0.7, "A": 0.7, "C": 0.7, "V": 0.7}},
  "rationales": {{"U":"...","A":"...","C":"...","V":"..."}},
  "suggestions": {{"U":"...","A":"...","C":"...","V":"..."}},
  "issues": [
    {{"type":"U|A|C|V","evidence":"引用原文片段","rewrite":"改写文本"}}
  ]
}}
"""


def score_requirement(
    rater: Rater, item: str, text: str, out_dir: str | None = None
) -> dict[str, Any]:
    if rater.provider is None:
        raise RuntimeError(f"[{rater.name}] Missing provider/API key for live scoring")
    messages = [
        {"role": "system", "content": SCORING_SYSTEM},
        {"role": "user", "content": SCORING_USER_TEMPLATE.format(item=item, text=text)},
    ]
    # IMPORTANT: pass out_dir so raw/fixed/bad_json logs are persisted
    data = call_llm_json(
        rater, messages, temperature=TEMPERATURE_SCORE, out_dir=out_dir, stage="score", item=item
    )

    if isinstance(data, dict):
        for k in ("result", "data", "output", "payload"):
            if isinstance(data.get(k), dict):
                data = data[k]
                break

    items_list = None
    if isinstance(data, list):
        items_list = data
    elif isinstance(data, dict) and isinstance(data.get("items"), list):
        items_list = data["items"]

    if isinstance(items_list, list):
        want = normalize_item(item)
        target = None
        for it in items_list:
            if isinstance(it, dict) and normalize_item(it.get("item", "")) == want:
                target = it
                break
        if target is None and len(items_list) == 1 and isinstance(items_list[0], dict):
            target = items_list[0]
        if target is not None:
            data = target

    if isinstance(data, dict):
        if "scores" not in data and "score" in data:
            data["scores"] = data["score"]
        if "confidences" not in data and "confidence" in data:
            data["confidences"] = data["confidence"]

        def _remap_dims(d: Any) -> Any:
            if not isinstance(d, dict):
                return d
            return {INPUT_DIM_ALIASES.get(k, k): v for k, v in d.items()}

        if "scores" in data:
            data["scores"] = _remap_dims(data["scores"])
        if "confidences" in data:
            data["confidences"] = _remap_dims(data["confidences"])

    try:
        return validate_scoring_payload(data, rater.name)
    except RuntimeError:
        dump_invalid_output(out_dir, "score", rater.name, item, data)
        raise


def flatten_scoring_output(
    rater: str, item: str, data: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      - rating_long: rows per dim (score/confidence/rationale/suggestion)
      - issues_long: rows per issue (type/evidence/rewrite)
    """
    rows = []
    for sdim in ["U", "A", "C", "V"]:
        rows.append(
            {
                "rater": rater,
                "item": item,
                "dim": sdim,
                "dimension": SHORT_DIM[sdim],
                "score": float(data["scores"][sdim]),
                "confidence": float(data["confidences"][sdim]),
                "rationale": str(data.get("rationales", {}).get(sdim, ""))[:4000],
                "suggestion": str(data.get("suggestions", {}).get(sdim, ""))[:4000],
            }
        )
    rating_long = pd.DataFrame(rows)

    issues = data.get("issues", []) or []
    irows = []
    for it in issues:
        t = str(it.get("type", "")).strip().upper()
        if t not in ["U", "A", "C", "V"]:
            continue
        irows.append(
            {
                "rater": rater,
                "item": item,
                "type": t,
                "dimension": SHORT_DIM[t],
                "evidence": str(it.get("evidence", ""))[:2000],
                "rewrite": str(it.get("rewrite", ""))[:4000],
            }
        )
    issues_long = (
        pd.DataFrame(irows)
        if irows
        else pd.DataFrame(columns=["rater", "item", "type", "dimension", "evidence", "rewrite"])
    )
    return rating_long, issues_long


def weighted_team_score(ratings_long: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """
    Team score per item×dim using w * recalibrated_conf.
    """
    df = ratings_long.copy()
    df["w"] = df["rater"].map(weights).fillna(0.0)
    df["pc"] = df["confidence"].apply(recalibrate_conf)
    df["cw"] = df["w"] * df["pc"]

    def _agg(g: pd.DataFrame) -> pd.Series:
        denom = float(g["cw"].sum())
        if denom <= 0:
            val = float(g["score"].mean())
        else:
            val = float((g["cw"] * g["score"]).sum() / denom)
        return pd.Series({"team_score": val})

    out = (
        df.groupby(["item", "dim"], as_index=False)[["cw", "score"]]
        .apply(_agg)
        .reset_index(drop=True)
    )
    return out


def compute_consensus_stats(ratings_long: pd.DataFrame) -> pd.DataFrame:
    """
    For hot-cell detection: range/IQR per item×dim across raters.
    """
    df = ratings_long.copy()

    def _agg(g: pd.DataFrame) -> pd.Series:
        scores = g["score"].to_numpy(dtype=float)
        med = float(np.median(scores))
        rng = float(np.max(scores) - np.min(scores))
        iqr = float(np.subtract(*np.percentile(scores, [75, 25])))
        return pd.Series({"median": med, "range": rng, "IQR": iqr})

    c = df.groupby(["item", "dim"], as_index=False)[["score"]].apply(_agg).reset_index(drop=True)
    return c


def mark_hot_cells(ratings_long: pd.DataFrame) -> pd.DataFrame:
    """
    Hot cell = (range>=2) or (IQR>=1) or (max abs delta to median >=2)
    """
    cons = compute_consensus_stats(ratings_long)
    df = ratings_long.merge(cons, on=["item", "dim"], how="left")
    df["abs_delta"] = (df["score"] - df["median"]).abs()

    max_abs = (
        df.groupby(["item", "dim"], as_index=False)["abs_delta"]
        .max()
        .rename(columns={"abs_delta": "max_abs_delta"})
    )
    cons2 = cons.merge(max_abs, on=["item", "dim"], how="left").fillna({"max_abs_delta": 0.0})

    cons2["is_hot"] = (
        (cons2["range"] >= HOTCELL_RULES["range_ge"])
        | (cons2["IQR"] >= HOTCELL_RULES["iqr_ge"])
        | (cons2["max_abs_delta"] >= HOTCELL_RULES["abs_delta_ge"])
    )
    return cons2


def collect_initial_scoring_outputs(
    raters: list[Rater],
    req_df: pd.DataFrame,
    out_dir: str,
    round0_cache_dir: str | Path = "",
    require_round0_cache: bool = False,
) -> dict[str, Any]:
    all_ratings = []
    all_issues = []
    disabled_scoring_raters = set()
    raw_logs = []
    cache_hits = 0
    cache_misses = 0
    cache_skips = 0

    cache_path = str(round0_cache_dir or "")
    archive = ReplayCacheArchive(cache_path) if cache_path.lower().endswith(".jsonl.gz") else None
    writable_cache = cache_path if archive is None else ""
    if writable_cache:
        ensure_dir(writable_cache)

    for _, rrow in req_df.iterrows():
        item = rrow["item"]
        text = rrow["text"]
        for r in raters:
            if r.name in disabled_scoring_raters:
                continue

            data = None
            source = "live"
            cache_status = "miss"

            if round0_cache_dir:
                cache_status, cached = load_round0_cache_entry(archive or cache_path, r.name, item)
                if cache_status == "hit":
                    data = cached
                    source = "round0_cache"
                    cache_hits += 1
                elif cache_status == "skip":
                    cache_skips += 1
                    disabled_scoring_raters.add(r.name)
                    raw_logs.append(
                        {
                            "stage": "score",
                            "rater": r.name,
                            "item": item,
                            "source": "round0_cache_error",
                            "cache_status": cache_status,
                            "error": cached.get("error", "") if isinstance(cached, dict) else "",
                        }
                    )
                    continue

            if data is None:
                cache_misses += 1
                if require_round0_cache:
                    raise RuntimeError(f"Missing round-0 cache for rater={r.name}, item={item}")
                try:
                    data = score_requirement(r, item, text, out_dir=out_dir)
                    if writable_cache:
                        save_round0_cache_payload(writable_cache, r.name, item, data)
                except RuntimeError as e:
                    if is_skippable_rater_error(e):
                        if writable_cache:
                            save_round0_cache_error(writable_cache, r.name, item, str(e))
                        print(f"{e} -> disable rater for this case")
                        disabled_scoring_raters.add(r.name)
                        raw_logs.append(
                            {
                                "stage": "score",
                                "rater": r.name,
                                "item": item,
                                "source": "live_error",
                                "cache_status": cache_status,
                                "error": str(e),
                            }
                        )
                        continue
                    raise

            raw_logs.append(
                {
                    "stage": "score",
                    "rater": r.name,
                    "item": item,
                    "source": source,
                    "cache_status": cache_status,
                    "raw": data,
                }
            )
            rating_long, issues_long = flatten_scoring_output(r.name, item, data)
            all_ratings.append(rating_long)
            all_issues.append(issues_long)

    if not all_ratings:
        raise RuntimeError("No successful rater outputs were collected for this case.")

    ratings_long = pd.concat(all_ratings, ignore_index=True)
    # Empty per-reviewer tables have object columns. Including them in a
    # pandas 3 concat changes the string keys used to join outlier evidence.
    populated = [frame for frame in all_issues if not frame.empty]
    issues_long = pd.concat(populated, ignore_index=True) if populated else all_issues[0].copy()
    if disabled_scoring_raters:
        ratings_long = ratings_long[~ratings_long["rater"].isin(disabled_scoring_raters)].copy()
        issues_long = issues_long[~issues_long["rater"].isin(disabled_scoring_raters)].copy()
    if ratings_long.empty:
        raise RuntimeError("All collected scoring rows were removed after skipping failed raters.")

    active_raters = [r for r in raters if r.name not in disabled_scoring_raters]
    if not active_raters:
        raise RuntimeError("All raters were skipped during initial scoring for this case.")

    return {
        "ratings_long": ratings_long,
        "issues_long": issues_long,
        "raw_logs": raw_logs,
        "active_raters": active_raters,
        "disabled_scoring_raters": disabled_scoring_raters,
        "round0_cache_stats": {
            "cache_dir": cache_path,
            "require_cache": bool(require_round0_cache),
            "hits": int(cache_hits),
            "misses": int(cache_misses),
            "skip_markers": int(cache_skips),
        },
    }
