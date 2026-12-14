import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

SCRIPT_DIR = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "roundtable"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

MODULE_PATH = SCRIPT_DIR / "backfill_round0_cache.py"
SPEC = importlib.util.spec_from_file_location("backfill_round0_cache", MODULE_PATH)
BACKFILL = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BACKFILL)


def make_payload(score_v=2):
    return {
        "scores": {"U": 3, "A": 3, "C": 3, "V": score_v},
        "confidences": {"U": 0.7, "A": 0.7, "C": 0.7, "V": 0.8},
        "rationales": {"U": "", "A": "", "C": "", "V": "缺少验收条件"},
        "suggestions": {"U": "", "A": "", "C": "", "V": "系统必须输出验收记录"},
        "issues": [{"type": "V", "evidence": "缺少验收条件", "rewrite": "系统必须输出验收记录"}],
    }


class BackfillRound0CacheTests(unittest.TestCase):
    def test_extract_success_payloads_filters_non_score(self):
        rows = [
            {"stage": "score", "rater": "qwen", "item": "R1", "raw": make_payload(5)},
            {"stage": "discuss", "rater": "qwen", "item": "R1", "raw": make_payload(1)},
        ]
        payloads = BACKFILL.extract_success_payloads(rows)
        self.assertEqual(list(payloads.keys()), [("qwen", "R1")])
        self.assertEqual(payloads[("qwen", "R1")]["scores"]["V"], 5)

    def test_extract_failure_markers_ignores_successful_keys(self):
        rows = [
            {"stage": "score", "rater": "qwen", "item": "R1", "kind": "error", "error": "429"},
            {"stage": "score", "rater": "qwen", "item": "R1", "kind": "parsed_ok"},
            {"stage": "score", "rater": "glm5", "item": "R1", "kind": "error", "error": "TIMEOUT"},
        ]
        failures = BACKFILL.extract_failure_markers(rows, success_keys={("qwen", "R1")})
        self.assertNotIn(("qwen", "R1"), failures)
        self.assertEqual(failures[("glm5", "R1")], "TIMEOUT")

    def test_backfill_case_writes_payload_and_error_marker(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_root = pathlib.Path(tmpdir) / "output"
            cache_root = pathlib.Path(tmpdir) / "cache"
            case_dir = source_root / "2004 - rlcs"
            logs_dir = case_dir / "logs"
            logs_dir.mkdir(parents=True)

            run_summary = [
                {"stage": "score", "rater": "qwen", "item": "R1", "raw": make_payload(4)},
                {"stage": "discuss", "rater": "qwen", "item": "R1", "raw": {"round": 1}},
            ]
            raw_logs = [
                {"stage": "score", "rater": "qwen", "item": "R1", "kind": "parsed_ok"},
                {
                    "stage": "score",
                    "rater": "openai_gpt",
                    "item": "R1",
                    "kind": "error",
                    "error": "429",
                },
            ]

            with open(logs_dir / "run_summary.jsonl", "w", encoding="utf-8") as f:
                for row in run_summary:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(logs_dir / "raw_logs.jsonl", "w", encoding="utf-8") as f:
                for row in raw_logs:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            summary = BACKFILL.backfill_case(str(case_dir), str(cache_root), overwrite=False)
            self.assertEqual(summary["written_payloads"], 1)
            self.assertEqual(summary["written_errors"], 1)
            self.assertTrue((cache_root / "2004 - rlcs" / "qwen" / "R1.json").exists())
            self.assertTrue((cache_root / "2004 - rlcs" / "openai_gpt" / "R1.error.json").exists())


if __name__ == "__main__":
    unittest.main()
