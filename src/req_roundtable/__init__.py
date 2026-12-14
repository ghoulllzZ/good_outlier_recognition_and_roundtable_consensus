"""Public API for requirements review and offline replay."""

from .cache import ReplayCacheArchive, extract_replay_cache_to_dir, load_replay_cache_index
from .io_utils import load_requirements_csv
from .json_repair import RoundtableRevisionSchema, ScoringPayloadSchema
from .llm_client import LLMProvider, MockLLMProvider, OpenAICompatProvider, Rater
from .outlier import build_outlier_events, compute_outlier_quality
from .roundtable import export_excel, prepare_treatment_context, run_mock_demo, run_roundtable
from .scoring import collect_initial_scoring_outputs, score_requirement
from .treatments import (
    TreatmentConfig,
    load_raters_from_models_json,
    resolve_treatment_config,
    select_treatment_raters,
)
from .weighting import compute_weights_from_outliers

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "LLMProvider",
    "MockLLMProvider",
    "OpenAICompatProvider",
    "Rater",
    "ReplayCacheArchive",
    "RoundtableRevisionSchema",
    "ScoringPayloadSchema",
    "TreatmentConfig",
    "build_outlier_events",
    "collect_initial_scoring_outputs",
    "compute_outlier_quality",
    "compute_weights_from_outliers",
    "export_excel",
    "extract_replay_cache_to_dir",
    "load_raters_from_models_json",
    "load_replay_cache_index",
    "load_requirements_csv",
    "prepare_treatment_context",
    "resolve_treatment_config",
    "run_mock_demo",
    "run_roundtable",
    "score_requirement",
    "select_treatment_raters",
]
