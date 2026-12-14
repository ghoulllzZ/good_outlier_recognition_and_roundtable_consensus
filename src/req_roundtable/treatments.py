"""Experimental treatments and rater selection."""

import json
import os
import re
from dataclasses import dataclass

from .llm_client import (
    DEFAULT_MIN_REQUEST_INTERVAL,
    DEFAULT_REQUEST_TIMEOUT,
    MAX_429_RETRIES,
    MAX_TIMEOUT_RETRIES,
    RETRY_429_BASE_SLEEP,
    RETRY_429_MAX_SLEEP,
    RETRY_TIMEOUT_BASE_SLEEP,
    RETRY_TIMEOUT_MAX_SLEEP,
    OpenAICompatProvider,
    Rater,
)


@dataclass(frozen=True)
class TreatmentConfig:
    key: str
    label: str
    use_roundtable: bool
    use_outlier_pipeline: bool
    use_quality_scores: bool
    recompute_weights: bool
    fixed_candidate_pairs: bool
    force_equal_weights: bool
    requires_single_rater: bool = False


TREATMENT_CONFIGS: dict[str, TreatmentConfig] = {
    "single_llm": TreatmentConfig(
        key="single_llm",
        label="Single-LLM",
        use_roundtable=False,
        use_outlier_pipeline=False,
        use_quality_scores=False,
        recompute_weights=False,
        fixed_candidate_pairs=False,
        force_equal_weights=True,
        requires_single_rater=True,
    ),
    "equal_weight_aggregation": TreatmentConfig(
        key="equal_weight_aggregation",
        label="Equal-Weight Aggregation",
        use_roundtable=False,
        use_outlier_pipeline=False,
        use_quality_scores=False,
        recompute_weights=False,
        fixed_candidate_pairs=False,
        force_equal_weights=True,
    ),
    "roundtable_no_weighting": TreatmentConfig(
        key="roundtable_no_weighting",
        label="Roundtable w/o Weighting",
        use_roundtable=True,
        use_outlier_pipeline=False,
        use_quality_scores=False,
        recompute_weights=False,
        fixed_candidate_pairs=False,
        force_equal_weights=True,
    ),
    "full_method_equal_weights": TreatmentConfig(
        key="full_method_equal_weights",
        label="Full Method w/o Fixed Weighting",
        use_roundtable=True,
        use_outlier_pipeline=True,
        use_quality_scores=True,
        recompute_weights=False,
        fixed_candidate_pairs=True,
        force_equal_weights=True,
    ),
    "full_method": TreatmentConfig(
        key="full_method",
        label="Full Method",
        use_roundtable=True,
        use_outlier_pipeline=True,
        use_quality_scores=True,
        recompute_weights=True,
        fixed_candidate_pairs=True,
        force_equal_weights=False,
    ),
}

TREATMENT_ALIASES = {
    "single_llm": "single_llm",
    "single_llm_baseline": "single_llm",
    "single-llm": "single_llm",
    "singlellm": "single_llm",
    "equal_weight_aggregation": "equal_weight_aggregation",
    "equal-weight-aggregation": "equal_weight_aggregation",
    "equal_weight": "equal_weight_aggregation",
    "equal-weight": "equal_weight_aggregation",
    "roundtable_no_weighting": "roundtable_no_weighting",
    "roundtable-no-weighting": "roundtable_no_weighting",
    "roundtable_wo_weighting": "roundtable_no_weighting",
    "roundtable_w_o_weighting": "roundtable_no_weighting",
    "roundtable_without_weighting": "roundtable_no_weighting",
    "full_method_equal_weights": "full_method_equal_weights",
    "full-method-equal-weights": "full_method_equal_weights",
    "full_method_without_fixed_weighting": "full_method_equal_weights",
    "full-method-without-fixed-weighting": "full_method_equal_weights",
    "full_method_wo_fixed_weighting": "full_method_equal_weights",
    "full_method_w_o_fixed_weighting": "full_method_equal_weights",
    "full_method": "full_method",
    "full-method": "full_method",
    "full": "full_method",
}


def canonicalize_treatment_name(value: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    mapped = TREATMENT_ALIASES.get(token)
    if not mapped:
        valid = ", ".join(sorted(TREATMENT_CONFIGS))
        raise ValueError(f"Unknown treatment '{value}'. Valid values: {valid}")
    return mapped


def resolve_treatment_config(value: str) -> TreatmentConfig:
    return TREATMENT_CONFIGS[canonicalize_treatment_name(value)]


def select_treatment_raters(
    raters: list["Rater"],
    treatment: TreatmentConfig,
    single_rater: str = "",
) -> list["Rater"]:
    if not treatment.requires_single_rater:
        if single_rater:
            raise ValueError("--single_rater is only valid with --treatment single_llm")
        return raters

    if single_rater:
        wanted = single_rater.strip().lower()
        chosen = [r for r in raters if r.name.strip().lower() == wanted]
        if not chosen:
            names = ", ".join(r.name for r in raters)
            raise ValueError(f"Unknown single rater '{single_rater}'. Available raters: {names}")
        return chosen

    if len(raters) == 1:
        return raters

    names = ", ".join(r.name for r in raters)
    raise ValueError(
        f"--treatment single_llm requires --single_rater when multiple raters are configured: {names}"
    )


def load_raters_from_models_json(
    models_json: str, allow_missing_api_keys: bool = False
) -> list[Rater]:
    with open(models_json, encoding="utf-8") as f:
        cfg = json.load(f)
    raters_cfg = cfg.get("raters", [])
    if not raters_cfg:
        raise ValueError("models.json missing raters")
    raters = []
    for rc in raters_cfg:
        name = str(rc["name"]).strip()
        base_url = str(rc["base_url"]).strip()
        model = str(rc["model"]).strip()
        api_key_env = str(rc.get("api_key_env", "")).strip()
        api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        if not api_key:
            if allow_missing_api_keys:
                raters.append(Rater(name=name, provider=None))
                continue
            raise ValueError(f"Missing API key for rater '{name}'. Set env '{api_key_env}'.")
        prov = OpenAICompatProvider(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=float(rc.get("timeout", DEFAULT_REQUEST_TIMEOUT)),
            min_interval_sec=float(rc.get("min_interval_sec", DEFAULT_MIN_REQUEST_INTERVAL)),
            max_429_retries=int(rc.get("max_429_retries", MAX_429_RETRIES)),
            retry_429_base_sleep=float(rc.get("retry_429_base_sleep", RETRY_429_BASE_SLEEP)),
            retry_429_max_sleep=float(rc.get("retry_429_max_sleep", RETRY_429_MAX_SLEEP)),
            max_timeout_retries=int(rc.get("max_timeout_retries", MAX_TIMEOUT_RETRIES)),
            retry_timeout_base_sleep=float(
                rc.get("retry_timeout_base_sleep", RETRY_TIMEOUT_BASE_SLEEP)
            ),
            retry_timeout_max_sleep=float(
                rc.get("retry_timeout_max_sleep", RETRY_TIMEOUT_MAX_SLEEP)
            ),
        )
        raters.append(Rater(name=name, provider=prov))
    return raters
