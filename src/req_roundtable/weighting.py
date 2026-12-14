"""Document weights, cross-document priors and model profiles."""

import os

import numpy as np
import pandas as pd

from .dimensions import DIM_SHORT, DIMENSIONS, SHORT_DIM
from .io_utils import empty_df, normalize_item, read_csv_smart

DEFAULT_LAMBDA_BAD = 1.5
DEFAULT_BETA_WEIGHT = 1.0
DEFAULT_WEIGHT_SCORE_PRIOR = 3.0
DEFAULT_DOC_EVIDENCE_PRIOR = 4.0

MODEL_PROFILE_COLUMNS = [
    "rater",
    "G",
    "B",
    "weight_raw",
    "weight",
    "n_good",
    "n_bad",
    "n_uncertain",
    "n_outliers",
]


# Confidence recalibration (RECONCILE-style)
def recalibrate_conf(p: float) -> float:
    p = float(p)
    if p >= 1.0:
        return 1.0
    if p >= 0.9:
        return 0.8
    if p >= 0.8:
        return 0.5
    if p > 0.6:
        return 0.3
    return 0.1


def normalize_weight_map(
    raters: list[str], weights: dict[str, float] | None = None
) -> dict[str, float]:
    if not raters:
        return {}
    if not weights:
        return {r: 1.0 / len(raters) for r in raters}

    vals = []
    for r in raters:
        try:
            vals.append(max(float(weights.get(r, 0.0)), 0.0))
        except (TypeError, ValueError):
            vals.append(0.0)

    total = float(sum(vals))
    if total <= 0.0:
        return {r: 1.0 / len(raters) for r in raters}
    return {r: v / total for r, v in zip(raters, vals, strict=False)}


def stable_softmax(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    arr = np.asarray(scores, dtype=float)
    arr = arr - np.nanmax(arr)
    raw = np.exp(arr)
    total = float(np.nansum(raw))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(arr.shape, 1.0 / len(arr), dtype=float)
    return raw / total


# Weight computation hyperparams (only used if not providing weights.csv)
LAMBDA_BAD_GLOBAL = 1.2
LAMBDA_BAD_HOT = 1.0
LAMBDA_GOOD_HOT = 0.6

# For OutlierIndex built from analyze report metrics (min-max normalized, then weighted sum)
OUTLIER_METRICS_WEIGHTS = {
    "avg_distance_to_others": 0.35,
    "contribution(G-G_minus)": 0.35,
    "bias_abs": 0.15,
    "mean_abs_delta": 0.15,
}

# Network / retry


def compute_weights_from_outliers(
    outlier_quality: pd.DataFrame,
    outlier_decisions: pd.DataFrame,
    raters: list[str],
    prior_weights: dict[str, float] | None = None,
    lam_bad: float = DEFAULT_LAMBDA_BAD,
    beta: float = DEFAULT_BETA_WEIGHT,
    score_prior: float = DEFAULT_WEIGHT_SCORE_PRIOR,
    evidence_prior: float = DEFAULT_DOC_EVIDENCE_PRIOR,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Stage-4: prior-guided fixed weights for the current document.
      prior_r = cross-document prior if provided, else uniform
      G_r = sum(abs_dev * Q) over good
      B_r = sum(abs_dev * (1-Q)) over bad
      s_r = (G_r - lam_bad*B_r) / (score_prior + n_good + n_bad)
      rho_doc = total_signal / (total_signal + evidence_prior)
      w_doc = softmax(beta * s_r)
      w_final = (1-rho_doc) * prior + rho_doc * w_doc
    Returns (weights_dict, model_profile_df).
    """
    prior = normalize_weight_map(raters, prior_weights)
    if outlier_decisions.empty or outlier_quality.empty:
        w = prior
        prof = pd.DataFrame(
            {
                "rater": raters,
                "G": 0.0,
                "B": 0.0,
                "weight_raw": 1.0,
                "weight": list(w.values()),
                "n_good": 0,
                "n_bad": 0,
                "n_uncertain": 0,
                "n_outliers": 0,
            }
        )
        return w, prof

    q = outlier_quality.merge(
        outlier_decisions[["rater", "item", "dim", "decision"]],
        on=["rater", "item", "dim"],
        how="left",
    )
    q["abs"] = q["abs_deviation"].astype(float)
    q["Q"] = q["Q"].astype(float)
    q["decision"] = q["decision"].fillna("uncertain")

    rows = []
    total_signal = 0.0
    for r in raters:
        gr = q[(q["rater"] == r) & (q["decision"] == "good")]
        br = q[(q["rater"] == r) & (q["decision"] == "bad")]
        ur = q[(q["rater"] == r) & (q["decision"] == "uncertain")]
        G = float((gr["abs"] * gr["Q"]).sum()) if not gr.empty else 0.0
        B = float((br["abs"] * (1.0 - br["Q"])).sum()) if not br.empty else 0.0
        decisive = int(len(gr) + len(br))
        total_signal += G + B
        score = (
            (G - float(lam_bad) * B) / float(float(score_prior) + decisive) if decisive > 0 else 0.0
        )
        rows.append(
            {
                "rater": r,
                "G": G,
                "B": B,
                "n_good": int(len(gr)),
                "n_bad": int(len(br)),
                "n_uncertain": int(len(ur)),
                "n_outliers": int(len(gr) + len(br) + len(ur)),
                "_score": score,
            }
        )
    prof = pd.DataFrame(rows)
    doc_scores = float(beta) * prof["_score"].to_numpy(dtype=float)
    doc_weights = stable_softmax(doc_scores)
    rho_doc = (
        total_signal / float(total_signal + float(evidence_prior)) if total_signal > 0.0 else 0.0
    )
    prior_vec = np.array([prior[r] for r in prof["rater"]], dtype=float)
    final_weights = (1.0 - rho_doc) * prior_vec + rho_doc * doc_weights
    total = float(final_weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        final_weights = prior_vec
        total = float(final_weights.sum())
    prof["weight_raw"] = doc_weights
    prof["weight"] = final_weights / total if total > 0.0 else prior_vec
    prof = prof.drop(columns=["_score"])
    weights = dict(zip(prof["rater"], prof["weight"], strict=False))
    return weights, prof


def build_default_model_profile(raters: list[str], weights: dict[str, float]) -> pd.DataFrame:
    w = normalize_weight_map(raters, weights)
    rows = []
    for r in raters:
        rows.append(
            {
                "rater": r,
                "G": 0.0,
                "B": 0.0,
                "weight_raw": float(w.get(r, 0.0)),
                "weight": float(w.get(r, 0.0)),
                "n_good": 0,
                "n_bad": 0,
                "n_uncertain": 0,
                "n_outliers": 0,
            }
        )
    return pd.DataFrame(rows, columns=MODEL_PROFILE_COLUMNS)


def augment_missing_good_issue_rows(
    issues_long: pd.DataFrame,
    good_flags: pd.DataFrame,
    ratings_long: pd.DataFrame,
) -> pd.DataFrame:
    if good_flags.empty:
        return issues_long

    have = (
        issues_long[["rater", "item", "type"]].drop_duplicates()
        if not issues_long.empty
        else empty_df(["rater", "item", "type"])
    )
    miss = good_flags.merge(have, on=["rater", "item", "type"], how="left", indicator=True)
    miss = miss[miss["_merge"] == "left_only"][["rater", "item", "type"]]
    if miss.empty:
        return issues_long

    sug = ratings_long[["rater", "item", "dim", "suggestion"]].rename(columns={"dim": "type"})
    miss = miss.merge(sug, on=["rater", "item", "type"], how="left")
    miss["dimension"] = miss["type"].map(SHORT_DIM)
    miss["evidence"] = ""
    miss["rewrite"] = miss["suggestion"].fillna("")
    miss = miss[["rater", "item", "type", "dimension", "evidence", "rewrite"]]
    return pd.concat([issues_long, miss], ignore_index=True, sort=False)


def load_weights_csv(path: str) -> dict[str, float]:
    df = read_csv_smart(path)
    need = ["rater", "weight"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns {miss}; got {list(df.columns)}")
    df = df.copy()
    df["rater"] = df["rater"].astype(str).str.strip()
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.dropna(subset=["weight"])
    s = float(df["weight"].sum())
    if s <= 0:
        raise ValueError("weights sum <=0")
    df["weight"] = df["weight"] / s
    return dict(zip(df["rater"], df["weight"], strict=False))


def load_model_labels(path: str) -> pd.DataFrame:
    df = read_csv_smart(path)
    need = ["rater", "bad_global", "good_global"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns {miss}")
    df = df.copy()
    df["rater"] = df["rater"].astype(str).str.strip()
    df["bad_global"] = pd.to_numeric(df["bad_global"], errors="coerce").fillna(0).astype(int)
    df["good_global"] = pd.to_numeric(df["good_global"], errors="coerce").fillna(0).astype(int)
    return df[["rater", "bad_global", "good_global"]]


def load_hotcell_labels(path: str) -> pd.DataFrame:
    df = read_csv_smart(path)
    need = ["rater", "item", "dimension", "label"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns {miss}")
    df = df.copy()
    df["rater"] = df["rater"].astype(str).str.strip()
    df["item"] = df["item"].apply(normalize_item)
    df["dimension"] = df["dimension"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    # normalize dimension to U/A/C/V if needed
    # accept "Unambiguous" etc
    dim2 = []
    for x in df["dimension"].tolist():
        if x.upper() in ["U", "A", "C", "V"]:
            dim2.append(x.upper())
        elif x in DIMENSIONS:
            dim2.append(DIM_SHORT[x])
        else:
            # fallback: first letter
            dim2.append(x[:1].upper())
    df["dim"] = dim2
    df["is_bad"] = df["label"].isin(["bad", "drop"]).astype(int)
    df["is_good"] = df["label"].isin(["good", "keep"]).astype(int)
    return df[["rater", "item", "dim", "is_bad", "is_good"]]


def minmax_norm(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    mn = float(np.nanmin(x.to_numpy())) if np.isfinite(np.nanmin(x.to_numpy())) else np.nan
    mx = float(np.nanmax(x.to_numpy())) if np.isfinite(np.nanmax(x.to_numpy())) else np.nan
    if pd.isna(mn) or pd.isna(mx):
        return pd.Series(np.nan, index=s.index)
    if mx == mn:
        return pd.Series(0.0, index=s.index)
    return (x - mn) / (mx - mn)


def compute_weights_from_analyze_report(
    report_xlsx: str,
    raters: list[str],
    model_labels_csv: str | None,
    hotcell_labels_csv: str | None,
) -> dict[str, float]:
    """
    Uses sheets from analyze_llm_likert_scores output (req-level):
      - avgdisg_req: avg_distance_to_others
      - loo_req: contribution(G-G_minus)
      - rater_summary_req: bias_to_median (=> bias_abs)
      - dev_summary_req: mean_abs_delta
    """
    with pd.ExcelFile(report_xlsx) as xl:
        avgdist_sh = next(
            (name for name in ("avgdist_req", "avgdisg_req") if name in xl.sheet_names), None
        )
        if avgdist_sh is None:
            raise ValueError(
                f"{report_xlsx} missing avgdist_req or avgdisg_req. Found: {xl.sheet_names}"
            )
        for sh in ("loo_req", "rater_summary_req", "dev_summary_req"):
            if sh not in xl.sheet_names:
                raise ValueError(f"{report_xlsx} missing sheet '{sh}'. Found: {xl.sheet_names}")

        avgdisg = xl.parse(avgdist_sh)
        loo = xl.parse("loo_req")
        rs = xl.parse("rater_summary_req")
        devs = xl.parse("dev_summary_req")

    # Build table
    df = pd.DataFrame({"rater": raters})
    # avg_distance_to_others
    if "avg_distance_to_others" not in avgdisg.columns:
        raise ValueError("avgdisg_req missing avg_distance_to_others")
    df = df.merge(avgdisg[["rater", "avg_distance_to_others"]], on="rater", how="left")

    # loo contribution
    if "contribution(G-G_minus)" not in loo.columns:
        raise ValueError("loo_req missing contribution(G-G_minus)")
    df = df.merge(loo[["rater", "contribution(G-G_minus)"]], on="rater", how="left")

    # bias abs
    if "bias_to_median" not in rs.columns:
        raise ValueError("rater_summary_req missing bias_to_median")
    rs2 = rs[["rater", "bias_to_median"]].copy()
    rs2["bias_abs"] = rs2["bias_to_median"].abs()
    df = df.merge(rs2[["rater", "bias_abs"]], on="rater", how="left")

    # mean abs delta
    if "mean_abs_delta" not in devs.columns:
        raise ValueError("dev_summary_req missing mean_abs_delta")
    df = df.merge(devs[["rater", "mean_abs_delta"]], on="rater", how="left")

    # normalize metrics and compute OutlierIndex
    oi = pd.Series(0.0, index=df.index, dtype=float)
    for m, a in OUTLIER_METRICS_WEIGHTS.items():
        df[f"norm_{m}"] = minmax_norm(df[m])
        oi += a * df[f"norm_{m}"].fillna(0.0)
    df["OI"] = oi

    # human labels
    bad_global = pd.Series(0.0, index=df.index)
    if model_labels_csv and os.path.exists(model_labels_csv):
        ml = load_model_labels(model_labels_csv)
        df = df.merge(ml[["rater", "bad_global"]], on="rater", how="left")
        bad_global = df["bad_global"].fillna(0.0).astype(float)
    else:
        df["bad_global"] = 0

    bad_hot_rate = pd.Series(0.0, index=df.index)
    good_hot_rate = pd.Series(0.0, index=df.index)
    if hotcell_labels_csv and os.path.exists(hotcell_labels_csv):
        hl = load_hotcell_labels(hotcell_labels_csv)
        agg = hl.groupby("rater", as_index=False).agg(
            bad_hot=("is_bad", "sum"), good_hot=("is_good", "sum"), total=("is_bad", "count")
        )
        agg["bad_hot_rate"] = agg["bad_hot"] / agg["total"].replace(0, np.nan)
        agg["good_hot_rate"] = agg["good_hot"] / agg["total"].replace(0, np.nan)
        df = df.merge(agg[["rater", "bad_hot_rate", "good_hot_rate"]], on="rater", how="left")
        bad_hot_rate = df["bad_hot_rate"].fillna(0.0).astype(float)
        good_hot_rate = df["good_hot_rate"].fillna(0.0).astype(float)
    else:
        df["bad_hot_rate"] = 0.0
        df["good_hot_rate"] = 0.0

    # Fixed weight formula (monotonic, interpretable)
    raw = np.exp(-df["OI"].fillna(0.0).to_numpy(dtype=float))
    raw *= np.exp(-LAMBDA_BAD_GLOBAL * bad_global.to_numpy(dtype=float))
    raw *= np.exp(-LAMBDA_BAD_HOT * bad_hot_rate.to_numpy(dtype=float))
    raw *= 1.0 + LAMBDA_GOOD_HOT * good_hot_rate.to_numpy(dtype=float)

    raw = np.maximum(raw, 1e-9)
    w = raw / raw.sum()

    df["weight"] = w
    # normalize again guard
    df["weight"] = df["weight"] / df["weight"].sum()

    return dict(zip(df["rater"], df["weight"], strict=False))
