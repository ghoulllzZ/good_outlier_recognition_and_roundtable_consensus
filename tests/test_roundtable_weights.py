import importlib.util
import pathlib
import tempfile
import unittest

import pandas as pd

from req_roundtable import scoring

MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "scripts"
    / "roundtable"
    / "roundtable_req_reconcile.py"
)
SPEC = importlib.util.spec_from_file_location("roundtable_req_reconcile", MODULE_PATH)
ROUND_TABLE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ROUND_TABLE)


def make_outlier_frames(entries):
    quality_rows = []
    decision_rows = []
    for idx, entry in enumerate(entries, start=1):
        item = entry.get("item", f"R{idx}")
        dim = entry.get("dim", "U")
        quality_rows.append(
            {
                "rater": entry["rater"],
                "item": item,
                "dim": dim,
                "abs_deviation": float(entry["abs_deviation"]),
                "Q": float(entry["Q"]),
            }
        )
        decision_rows.append(
            {
                "rater": entry["rater"],
                "item": item,
                "dim": dim,
                "decision": entry["decision"],
            }
        )
    return pd.DataFrame(quality_rows), pd.DataFrame(decision_rows)


def make_score_payload(score_v: float = 3.0):
    return {
        "scores": {"U": 3, "A": 3, "C": 3, "V": score_v},
        "confidences": {"U": 0.7, "A": 0.7, "C": 0.7, "V": 0.85},
        "rationales": {"U": "", "A": "", "C": "", "V": "缺少日志和验收条件。"},
        "suggestions": {"U": "", "A": "", "C": "", "V": "系统必须记录日志并提供验收条件。"},
        "issues": [
            {
                "type": "V",
                "evidence": "缺少日志和验收条件",
                "rewrite": "系统必须记录日志并提供验收条件。",
            }
        ],
    }


class ComputeWeightsFromOutliersTests(unittest.TestCase):
    def test_no_outliers_keep_prior_weights(self):
        raters = ["deepseek", "qwen", "openai_gpt"]
        prior = {"deepseek": 0.5, "qwen": 0.3, "openai_gpt": 0.2}
        quality, decisions = make_outlier_frames([])

        weights, profile = ROUND_TABLE.compute_weights_from_outliers(
            quality,
            decisions,
            raters=raters,
            prior_weights=prior,
        )

        self.assertAlmostEqual(weights["deepseek"], 0.5, places=6)
        self.assertAlmostEqual(weights["qwen"], 0.3, places=6)
        self.assertAlmostEqual(weights["openai_gpt"], 0.2, places=6)
        self.assertTrue((profile["n_outliers"] == 0).all())

    def test_single_bad_outlier_is_smoothed(self):
        raters = ["qwen", "kimi", "deepseek", "glm5"]
        quality, decisions = make_outlier_frames(
            [
                {"rater": "glm5", "abs_deviation": 2.0, "Q": 0.25, "decision": "bad"},
            ]
        )

        weights, _ = ROUND_TABLE.compute_weights_from_outliers(
            quality,
            decisions,
            raters=raters,
        )

        self.assertGreater(weights["glm5"], 0.15)
        self.assertLess(weights["glm5"], 0.25)
        self.assertLess(max(weights.values()), 0.30)

    def test_single_good_outlier_is_smoothed(self):
        raters = ["qwen", "kimi", "deepseek", "glm5"]
        quality, decisions = make_outlier_frames(
            [
                {"rater": "qwen", "abs_deviation": 2.0, "Q": 11.0 / 12.0, "decision": "good"},
            ]
        )

        weights, _ = ROUND_TABLE.compute_weights_from_outliers(
            quality,
            decisions,
            raters=raters,
        )

        self.assertGreater(weights["qwen"], 0.25)
        self.assertLess(weights["qwen"], 0.35)

    def test_repeated_good_outliers_still_separate_models(self):
        raters = ["qwen", "kimi", "deepseek", "glm5"]
        entries = []
        for idx in range(6):
            entries.append(
                {
                    "rater": "qwen",
                    "item": f"R{idx + 1}",
                    "dim": "V",
                    "abs_deviation": 2.0,
                    "Q": 0.9,
                    "decision": "good",
                }
            )
        quality, decisions = make_outlier_frames(entries)

        weights, _ = ROUND_TABLE.compute_weights_from_outliers(
            quality,
            decisions,
            raters=raters,
        )

        self.assertGreater(weights["qwen"], 0.40)
        self.assertGreater(weights["qwen"], weights["kimi"])
        self.assertGreater(weights["qwen"], weights["deepseek"])
        self.assertGreater(weights["qwen"], weights["glm5"])


class TreatmentConfigTests(unittest.TestCase):
    def test_resolve_treatment_alias(self):
        cfg = ROUND_TABLE.resolve_treatment_config("Roundtable w/o Weighting")
        self.assertEqual(cfg.key, "roundtable_no_weighting")
        self.assertTrue(cfg.use_roundtable)
        self.assertTrue(cfg.force_equal_weights)

    def test_single_llm_requires_explicit_rater_when_multiple_exist(self):
        cfg = ROUND_TABLE.resolve_treatment_config("single_llm")
        raters = [
            ROUND_TABLE.Rater(name="qwen", provider=None),
            ROUND_TABLE.Rater(name="deepseek", provider=None),
        ]
        with self.assertRaisesRegex(ValueError, "--single_rater"):
            ROUND_TABLE.select_treatment_raters(raters, cfg)

    def test_prepare_equal_weight_context_skips_outlier_pipeline(self):
        cfg = ROUND_TABLE.resolve_treatment_config("equal_weight_aggregation")
        req_df = pd.DataFrame([{"item": "R1", "text": "系统处理用户请求。"}])
        ratings_long = pd.DataFrame(
            [
                {
                    "rater": "qwen",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 5.0,
                    "confidence": 0.95,
                    "rationale": "缺少日志和验收条件，边界不明确。",
                    "suggestion": "系统必须在请求失败时输出错误码并记录日志。",
                },
                {
                    "rater": "deepseek",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 1.0,
                    "confidence": 0.80,
                    "rationale": "日志要求缺失。",
                    "suggestion": "系统应记录关键日志。",
                },
            ]
        )
        issues_long = pd.DataFrame(
            [
                {
                    "rater": "qwen",
                    "item": "R1",
                    "type": "V",
                    "dimension": "Verifiable",
                    "evidence": "未说明日志和验收条件",
                    "rewrite": "系统必须在请求失败时输出错误码并记录日志。",
                },
                {
                    "rater": "deepseek",
                    "item": "R1",
                    "type": "V",
                    "dimension": "Verifiable",
                    "evidence": "日志要求缺失",
                    "rewrite": "系统应记录关键日志。",
                },
            ]
        )

        prep = ROUND_TABLE.prepare_treatment_context(
            treatment=cfg,
            req_df=req_df,
            ratings_long=ratings_long,
            issues_long=issues_long,
            raters=["qwen", "deepseek"],
            prior_weights={"qwen": 0.9, "deepseek": 0.1},
        )

        self.assertTrue(prep["outlier_events"].empty)
        self.assertTrue(prep["outlier_quality"].empty)
        self.assertTrue(prep["outlier_decisions"].empty)
        self.assertTrue(prep["q_map"].empty)
        self.assertTrue(prep["candidate_pairs"].empty)
        self.assertAlmostEqual(prep["weights"]["qwen"], 0.5, places=6)
        self.assertAlmostEqual(prep["weights"]["deepseek"], 0.5, places=6)
        self.assertEqual(len(prep["issues_long"]), 2)

    def test_prepare_full_method_context_builds_weighted_candidates(self):
        cfg = ROUND_TABLE.resolve_treatment_config("full_method")
        req_df = pd.DataFrame([{"item": "R1", "text": "系统处理用户请求。"}])
        ratings_long = pd.DataFrame(
            [
                {
                    "rater": "qwen",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 5.0,
                    "confidence": 0.95,
                    "rationale": "缺少日志、输出状态和验收条件，边界不明确。",
                    "suggestion": "系统必须在请求失败时输出错误码并记录日志，响应时间不超过2秒。",
                },
                {
                    "rater": "deepseek",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 1.0,
                    "confidence": 0.82,
                    "rationale": "基本可验证。",
                    "suggestion": "维持原文。",
                },
                {
                    "rater": "glm5",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 1.0,
                    "confidence": 0.78,
                    "rationale": "未发现明显问题。",
                    "suggestion": "维持原文。",
                },
            ]
        )
        issues_long = pd.DataFrame(
            [
                {
                    "rater": "qwen",
                    "item": "R1",
                    "type": "V",
                    "dimension": "Verifiable",
                    "evidence": "未说明日志和验收条件",
                    "rewrite": "系统必须在请求失败时输出错误码并记录日志，响应时间不超过2秒。",
                },
            ]
        )

        prep = ROUND_TABLE.prepare_treatment_context(
            treatment=cfg,
            req_df=req_df,
            ratings_long=ratings_long,
            issues_long=issues_long,
            raters=["qwen", "deepseek", "glm5"],
            prior_weights={"qwen": 1 / 3, "deepseek": 1 / 3, "glm5": 1 / 3},
        )

        self.assertFalse(prep["outlier_events"].empty)
        self.assertFalse(prep["outlier_quality"].empty)
        self.assertFalse(prep["outlier_decisions"].empty)
        self.assertFalse(prep["q_map"].empty)
        self.assertFalse(prep["candidate_pairs"].empty)
        self.assertIn(
            ("R1", "V"),
            list(map(tuple, prep["candidate_pairs"][["item", "type"]].to_records(index=False))),
        )
        self.assertGreater(prep["weights"]["qwen"], prep["weights"]["deepseek"])
        self.assertGreater(prep["weights"]["qwen"], prep["weights"]["glm5"])

    def test_prepare_full_method_equal_weights_keeps_outlier_pipeline_but_not_weights(self):
        cfg = ROUND_TABLE.resolve_treatment_config("full_method_equal_weights")
        req_df = pd.DataFrame([{"item": "R1", "text": "系统处理用户请求。"}])
        ratings_long = pd.DataFrame(
            [
                {
                    "rater": "qwen",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 5.0,
                    "confidence": 0.95,
                    "rationale": "缺少日志、输出状态和验收条件，边界不明确。",
                    "suggestion": "系统必须在请求失败时输出错误码并记录日志，响应时间不超过2秒。",
                },
                {
                    "rater": "deepseek",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 1.0,
                    "confidence": 0.82,
                    "rationale": "基本可验证。",
                    "suggestion": "维持原文。",
                },
                {
                    "rater": "glm5",
                    "item": "R1",
                    "dim": "V",
                    "dimension": "Verifiable",
                    "score": 1.0,
                    "confidence": 0.78,
                    "rationale": "未发现明显问题。",
                    "suggestion": "维持原文。",
                },
            ]
        )
        issues_long = pd.DataFrame(
            [
                {
                    "rater": "qwen",
                    "item": "R1",
                    "type": "V",
                    "dimension": "Verifiable",
                    "evidence": "未说明日志和验收条件",
                    "rewrite": "系统必须在请求失败时输出错误码并记录日志，响应时间不超过2秒。",
                },
            ]
        )

        prep = ROUND_TABLE.prepare_treatment_context(
            treatment=cfg,
            req_df=req_df,
            ratings_long=ratings_long,
            issues_long=issues_long,
            raters=["qwen", "deepseek", "glm5"],
            prior_weights={"qwen": 0.8, "deepseek": 0.1, "glm5": 0.1},
        )

        self.assertTrue(cfg.use_outlier_pipeline)
        self.assertTrue(cfg.use_quality_scores)
        self.assertTrue(cfg.fixed_candidate_pairs)
        self.assertFalse(cfg.recompute_weights)
        self.assertTrue(cfg.force_equal_weights)
        self.assertFalse(prep["outlier_events"].empty)
        self.assertFalse(prep["outlier_quality"].empty)
        self.assertFalse(prep["outlier_decisions"].empty)
        self.assertFalse(prep["q_map"].empty)
        self.assertFalse(prep["candidate_pairs"].empty)
        self.assertAlmostEqual(prep["weights"]["qwen"], 1 / 3, places=6)
        self.assertAlmostEqual(prep["weights"]["deepseek"], 1 / 3, places=6)
        self.assertAlmostEqual(prep["weights"]["glm5"], 1 / 3, places=6)


class Round0CacheTests(unittest.TestCase):
    def test_round0_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = make_score_payload(4.0)
            ROUND_TABLE.save_round0_cache_payload(tmpdir, "qwen", "R1", payload)
            status, loaded = ROUND_TABLE.load_round0_cache_entry(tmpdir, "qwen", "R1")
            self.assertEqual(status, "hit")
            self.assertEqual(loaded["scores"]["V"], 4.0)

    def test_collect_initial_scoring_outputs_uses_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = make_score_payload(5.0)
            ROUND_TABLE.save_round0_cache_payload(tmpdir, "qwen", "R1", payload)
            req_df = pd.DataFrame([{"item": "R1", "text": "系统处理用户请求。"}])
            raters = [ROUND_TABLE.Rater(name="qwen", provider=None)]

            original = scoring.score_requirement
            try:

                def fail_if_called(*args, **kwargs):
                    raise AssertionError("score_requirement should not be called when cache exists")

                scoring.score_requirement = fail_if_called
                result = ROUND_TABLE.collect_initial_scoring_outputs(
                    raters=raters,
                    req_df=req_df,
                    out_dir=tmpdir,
                    round0_cache_dir=tmpdir,
                    require_round0_cache=True,
                )
            finally:
                scoring.score_requirement = original

            self.assertEqual(result["round0_cache_stats"]["hits"], 1)
            self.assertEqual(result["round0_cache_stats"]["misses"], 0)
            self.assertEqual(result["ratings_long"]["score"].max(), 5.0)

    def test_collect_initial_scoring_outputs_requires_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            req_df = pd.DataFrame([{"item": "R1", "text": "系统处理用户请求。"}])
            raters = [ROUND_TABLE.Rater(name="qwen", provider=None)]

            original = scoring.score_requirement
            try:

                def fail_if_called(*args, **kwargs):
                    raise AssertionError(
                        "score_requirement should not be called when require_round0_cache is set"
                    )

                scoring.score_requirement = fail_if_called
                with self.assertRaisesRegex(RuntimeError, "Missing round-0 cache"):
                    ROUND_TABLE.collect_initial_scoring_outputs(
                        raters=raters,
                        req_df=req_df,
                        out_dir=tmpdir,
                        round0_cache_dir=tmpdir,
                        require_round0_cache=True,
                    )
            finally:
                scoring.score_requirement = original


if __name__ == "__main__":
    unittest.main()
