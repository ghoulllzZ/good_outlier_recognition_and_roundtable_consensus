import importlib.util
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import requests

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


def make_http_error(status_code, retry_after=None):
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://example.invalid/v1/chat/completions"
    if retry_after is not None:
        response.headers["Retry-After"] = str(retry_after)
    return requests.exceptions.HTTPError(f"{status_code} error", response=response)


class RetryHelpersTests(unittest.TestCase):
    def test_parse_retry_after_seconds_numeric(self):
        self.assertEqual(ROUND_TABLE.parse_retry_after_seconds("12"), 12.0)

    @mock.patch.object(ROUND_TABLE.random, "uniform", return_value=0.0)
    def test_compute_retry_delay_uses_retry_after_header(self, _uniform):
        exc = make_http_error(429, retry_after="9")
        delay = ROUND_TABLE.compute_retry_delay_seconds(exc, attempt_idx=3)
        self.assertEqual(delay, 9.0)

    @mock.patch.object(ROUND_TABLE.random, "uniform", return_value=0.0)
    def test_call_llm_json_retries_429_and_then_succeeds(self, _uniform):
        class FakeProvider:
            def __init__(self):
                self.calls = 0
                self.max_429_retries = 2
                self.retry_429_base_sleep = 1.0
                self.retry_429_max_sleep = 4.0

            def chat(self, messages, temperature=0.2):
                self.calls += 1
                if self.calls == 1:
                    raise make_http_error(429)
                return '{"ok": true}'

        rater = ROUND_TABLE.Rater(name="fake", provider=FakeProvider())

        with mock.patch.object(ROUND_TABLE.time, "sleep") as sleep_mock:
            data = ROUND_TABLE.call_llm_json(
                rater,
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.2,
            )

        self.assertEqual(data, {"ok": True})
        self.assertEqual(rater.provider.calls, 2)
        sleep_mock.assert_called_once_with(1.0)

    @mock.patch.object(ROUND_TABLE.random, "uniform", return_value=0.0)
    def test_call_llm_json_retries_read_timeout_and_then_succeeds(self, _uniform):
        class FakeProvider:
            def __init__(self):
                self.calls = 0
                self.max_timeout_retries = 2
                self.retry_timeout_base_sleep = 3.0
                self.retry_timeout_max_sleep = 9.0

            def chat(self, messages, temperature=0.2):
                self.calls += 1
                if self.calls == 1:
                    raise requests.exceptions.ReadTimeout("timed out")
                return '{"ok": true}'

        rater = ROUND_TABLE.Rater(name="fake", provider=FakeProvider())

        with mock.patch.object(ROUND_TABLE.time, "sleep") as sleep_mock:
            data = ROUND_TABLE.call_llm_json(
                rater,
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.2,
            )

        self.assertEqual(data, {"ok": True})
        self.assertEqual(rater.provider.calls, 2)
        sleep_mock.assert_called_once_with(3.0)

    def test_load_raters_from_models_json_reads_timeout_settings(self):
        cfg = {
            "raters": [
                {
                    "name": "glm5",
                    "base_url": "https://open.bigmodel.cn/api/paas/v4",
                    "api_key_env": "FAKE_ZHIPU_API_KEY",
                    "model": "glm-5",
                    "timeout": 210.0,
                    "max_timeout_retries": 4,
                    "retry_timeout_base_sleep": 11.0,
                    "retry_timeout_max_sleep": 70.0,
                }
            ]
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(cfg, tmp)
            tmp_path = tmp.name
        try:
            with mock.patch.dict(os.environ, {"FAKE_ZHIPU_API_KEY": "test-key"}, clear=False):
                raters = ROUND_TABLE.load_raters_from_models_json(tmp_path)
        finally:
            os.unlink(tmp_path)

        self.assertEqual(len(raters), 1)
        provider = raters[0].provider
        self.assertEqual(provider.timeout, 210.0)
        self.assertEqual(provider.max_timeout_retries, 4)
        self.assertEqual(provider.retry_timeout_base_sleep, 11.0)
        self.assertEqual(provider.retry_timeout_max_sleep, 70.0)


if __name__ == "__main__":
    unittest.main()
