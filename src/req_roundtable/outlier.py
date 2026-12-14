"""Median deviations and six-component argument quality."""

import re

import pandas as pd

# Outlier & argument-quality workflow (fixed by design)
DEFAULT_OUTLIER_DELTA = 2
DEFAULT_TAU_GOOD = 0.60
DEFAULT_TAU_BAD = 0.30

OUTLIER_EVENT_COLUMNS = [
    "rater",
    "item",
    "dim",
    "dimension",
    "score",
    "confidence",
    "baseline_median",
    "deviation",
    "abs_deviation",
    "delta",
    "rationale",
    "suggestion",
]
OUTLIER_QUALITY_COLUMNS = [
    "rater",
    "item",
    "dim",
    "abs_deviation",
    "E_evidence",
    "F_falsifiable",
    "R_rewrite_exec",
    "S_specificity",
    "T_taxonomy_fit",
    "D_novelty",
    "Q",
    "hard_fail",
]
OUTLIER_DECISION_COLUMNS = ["rater", "item", "dim", "abs_deviation", "Q", "hard_fail", "decision"]


def build_outlier_events(
    ratings_long: pd.DataFrame, delta: int = DEFAULT_OUTLIER_DELTA
) -> pd.DataFrame:
    """
    Stage-1 (A): outlier events w.r.t. median baseline, per rater×item×dim.
    Outlier if abs(score - median(item,dim)) >= delta.
    """
    df = ratings_long.copy()
    # median baseline per (item,dim)
    med = (
        df.groupby(["item", "dim"], as_index=False)["score"]
        .median()
        .rename(columns={"score": "baseline_median"})
    )
    df = df.merge(med, on=["item", "dim"], how="left")
    df["deviation"] = df["score"] - df["baseline_median"]
    df["abs_deviation"] = df["deviation"].abs()
    out = df[df["abs_deviation"] >= float(delta)].copy()
    out["delta"] = float(delta)
    # keep only needed columns (+text-like fields if present)
    keep = [c for c in OUTLIER_EVENT_COLUMNS if c in out.columns]
    return out[keep].reset_index(drop=True)


def _contains_any(s: str, pats: list[str]) -> bool:
    s = s or ""
    return any((p in s) for p in pats)


def _has_measurement(s: str) -> bool:
    s = s or ""
    return bool(
        re.search(
            r"(\d+(\.\d+)?\s*(ms|s|秒|分钟|小时|%|次|条|个))|(不超过|至少|最多|范围|小于|大于|等于|<=|>=|=)",
            s,
        )
    )


def _score_evidence(evidence: str, text: str) -> int:
    e = (evidence or "").strip()
    if not e:
        return 0
    if text and e in text:
        return 2
    return 1


def _score_rewrite_exec(rewrite: str) -> int:
    r = (rewrite or "").strip()
    if not r:
        return 0
    # executable rewrite: has normative modal + (condition or measurable/IO)
    has_modal = bool(re.search(r"(必须|应当|应|需|需要|shall|must)", r, flags=re.I))
    has_cond = bool(re.search(r"(当|如果|在.+时|若|when|if)", r, flags=re.I))
    has_meas = _has_measurement(r)
    if has_modal and (has_cond or has_meas):
        return 2
    return 1


def _score_falsifiable(s: str) -> int:
    x = s or ""
    test_words = [
        "验收",
        "测试",
        "检查",
        "判断",
        "满足",
        "输出",
        "返回",
        "错误",
        "日志",
        "状态",
        "响应",
        "成功",
        "失败",
        "不超过",
        "至少",
        "最多",
        "准确",
        "延迟",
        "吞吐",
    ]
    if _contains_any(x, test_words):
        return 2 if _has_measurement(x) else 1
    return 0


def _score_specificity(rationale: str) -> int:
    x = rationale or ""
    if not x.strip():
        return 0
    kws = [
        "边界",
        "异常",
        "权限",
        "角色",
        "输入",
        "输出",
        "格式",
        "单位",
        "状态",
        "条件",
        "触发",
        "频率",
        "超时",
        "重试",
        "范围",
        "阈值",
        "参数",
        "依赖",
        "优先级",
        "一致性",
        "冲突",
        "前置",
    ]
    hit = sum(1 for k in kws if k in x)
    if hit >= 2:
        return 2
    if hit == 1:
        return 1
    # generic but non-empty rationale
    generic = ["不清晰", "歧义", "模糊", "不明确", "缺少", "需要补充"]
    return 1 if _contains_any(x, generic) else 0


def _score_taxonomy_fit(dim: str, rationale: str, rewrite: str, evidence: str) -> int:
    x = " ".join([(rationale or ""), (rewrite or ""), (evidence or "")])
    if not x.strip():
        return 0
    target = {
        "U": ["难以理解", "术语", "定义", "描述不清", "表述", "复杂", "可读性"],
        "A": ["歧义", "模糊", "不明确", "指代", "范围不明", "语义"],
        "C": ["错误", "不一致", "冲突", "逻辑", "矛盾", "不正确"],
        "V": ["验收", "测试", "可验证", "指标", "测量", "量化", "日志", "输出"],
    }.get(dim, [])
    if _contains_any(x, target):
        return 2
    return 1


def compute_outlier_quality(
    outlier_events: pd.DataFrame,
    req_df: pd.DataFrame,
    issues_long: pd.DataFrame,
    tau_good: float = DEFAULT_TAU_GOOD,
    tau_bad: float = DEFAULT_TAU_BAD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stage-2 (B) + Stage-3: rule-based argument-quality vectors + auto decision (good/bad/uncertain).
    Returns (quality_table, decisions_table).
    """
    if outlier_events.empty:
        return pd.DataFrame(columns=OUTLIER_QUALITY_COLUMNS), pd.DataFrame(
            columns=OUTLIER_DECISION_COLUMNS
        )

    req_map = dict(zip(req_df["item"], req_df["text"], strict=False))
    keys = ["rater", "item", "dim"]
    issues = issues_long.rename(columns={"type": "dim"})
    out = outlier_events.copy()
    if not issues.empty and set(keys).issubset(issues.columns):
        details = issues.reindex(columns=[*keys, "evidence", "rewrite"]).drop_duplicates(
            keys, keep="last"
        )
        out = out.merge(details, on=keys, how="left")
    for field in ("evidence", "rewrite", "rationale", "suggestion"):
        out[field] = out[field].fillna("") if field in out else ""
    out["text"] = out["item"].map(req_map).fillna("")
    out["rewrite2"] = out["rewrite"].where(
        out["rewrite"].astype(str).str.strip().ne(""), out["suggestion"]
    )

    # Legacy novelty counts distinct rubric keywords in this argument. The
    # original set difference A - (union - A) reduces exactly to A.
    novelty_kws = [
        "边界",
        "异常",
        "权限",
        "角色",
        "输入",
        "输出",
        "格式",
        "单位",
        "状态",
        "条件",
        "触发",
        "频率",
        "超时",
        "重试",
        "范围",
        "阈值",
        "参数",
        "一致性",
        "冲突",
        "前置",
        "歧义",
        "模糊",
        "术语",
        "定义",
        "验收",
        "测试",
        "量化",
        "指标",
    ]
    components = []
    for row in out.itertuples():
        evidence, rewrite, rationale = str(row.evidence), str(row.rewrite2), str(row.rationale)
        argument = " ".join([rationale, rewrite, evidence])
        components.append(
            {
                "E_evidence": _score_evidence(evidence, str(row.text)),
                "F_falsifiable": _score_falsifiable(rewrite + " " + rationale),
                "R_rewrite_exec": _score_rewrite_exec(rewrite),
                "S_specificity": _score_specificity(rationale),
                "T_taxonomy_fit": _score_taxonomy_fit(str(row.dim), rationale, rewrite, evidence),
                "D_novelty": min(2, sum(keyword in argument for keyword in novelty_kws)),
            }
        )
    quality = pd.DataFrame(components, index=out.index)
    out[quality.columns] = quality
    out["Q"] = quality.sum(axis=1) / 12.0
    out["hard_fail"] = (
        (out["E_evidence"] == 0) | (out["R_rewrite_exec"] == 0) | (out["T_taxonomy_fit"] == 0)
    )

    def _dec(row: pd.Series) -> str:
        if bool(row["hard_fail"]) or float(row["Q"]) <= float(tau_bad):
            return "bad"
        if float(row["Q"]) >= float(tau_good):
            return "good"
        return "uncertain"

    out["decision"] = out.apply(_dec, axis=1)

    quality_table = out[OUTLIER_QUALITY_COLUMNS].copy()
    decisions = out[OUTLIER_DECISION_COLUMNS].copy()
    return quality_table.reset_index(drop=True), decisions.reset_index(drop=True)
