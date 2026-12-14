"""Chat providers, retries and raw response logging."""

import json
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from .io_utils import append_jsonl
from .json_repair import _repair_to_strict_json, extract_first_json

DEFAULT_REQUEST_TIMEOUT = 120.0
MAX_RETRIES = 2
RETRY_SLEEP = 2.0
DEFAULT_MIN_REQUEST_INTERVAL = 1.5
MAX_429_RETRIES = 4
RETRY_429_BASE_SLEEP = 5.0
RETRY_429_MAX_SLEEP = 60.0
RETRY_429_JITTER = 0.5
MAX_TIMEOUT_RETRIES = 2
RETRY_TIMEOUT_BASE_SLEEP = 10.0
RETRY_TIMEOUT_MAX_SLEEP = 90.0
RETRY_TIMEOUT_JITTER = 1.0


class LLMProvider:
    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        raise NotImplementedError


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        min_interval_sec: float = DEFAULT_MIN_REQUEST_INTERVAL,
        max_429_retries: int = MAX_429_RETRIES,
        retry_429_base_sleep: float = RETRY_429_BASE_SLEEP,
        retry_429_max_sleep: float = RETRY_429_MAX_SLEEP,
        max_timeout_retries: int = MAX_TIMEOUT_RETRIES,
        retry_timeout_base_sleep: float = RETRY_TIMEOUT_BASE_SLEEP,
        retry_timeout_max_sleep: float = RETRY_TIMEOUT_MAX_SLEEP,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = max(float(timeout), 1.0)
        self.min_interval_sec = max(float(min_interval_sec), 0.0)
        self.max_429_retries = max(int(max_429_retries), 0)
        self.retry_429_base_sleep = max(float(retry_429_base_sleep), 0.0)
        self.retry_429_max_sleep = max(float(retry_429_max_sleep), self.retry_429_base_sleep)
        self.max_timeout_retries = max(int(max_timeout_retries), 0)
        self.retry_timeout_base_sleep = max(float(retry_timeout_base_sleep), 0.0)
        self.retry_timeout_max_sleep = max(
            float(retry_timeout_max_sleep), self.retry_timeout_base_sleep
        )
        self._next_request_ts = 0.0

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0:
            return
        now = time.monotonic()
        if self._next_request_ts > now:
            time.sleep(self._next_request_ts - now)
        self._next_request_ts = time.monotonic() + self.min_interval_sec

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        import requests

        self._throttle()
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": messages, "temperature": float(temperature)}
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


@dataclass
class Rater:
    name: str
    provider: LLMProvider | None


def get_http_status(exc: Exception) -> int | None:
    import requests

    if not isinstance(exc, requests.exceptions.HTTPError):
        return None
    return getattr(getattr(exc, "response", None), "status_code", None)


def parse_retry_after_seconds(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return max(float(text), 0.0)
    except (TypeError, ValueError):
        pass
    try:
        retry_dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if retry_dt is None:
        return None
    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=timezone.utc)
    delta = (retry_dt - datetime.now(timezone.utc)).total_seconds()
    return max(delta, 0.0)


def compute_retry_delay_seconds(
    exc: Exception,
    attempt_idx: int,
    default_sleep: float = RETRY_SLEEP,
    retry_429_base_sleep: float = RETRY_429_BASE_SLEEP,
    retry_429_max_sleep: float = RETRY_429_MAX_SLEEP,
    retry_timeout_base_sleep: float = RETRY_TIMEOUT_BASE_SLEEP,
    retry_timeout_max_sleep: float = RETRY_TIMEOUT_MAX_SLEEP,
) -> float:
    import requests

    status = get_http_status(exc)
    if isinstance(exc, requests.exceptions.ReadTimeout):
        backoff = retry_timeout_base_sleep * (2 ** max(int(attempt_idx), 0))
        jitter = random.uniform(0.0, RETRY_TIMEOUT_JITTER)
        return min(retry_timeout_max_sleep, backoff + jitter)
    if status == 429:
        retry_after = parse_retry_after_seconds(
            getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After")
        )
        if retry_after is not None and retry_after > 0:
            return retry_after
        backoff = retry_429_base_sleep * (2 ** max(int(attempt_idx), 0))
        jitter = random.uniform(0.0, RETRY_429_JITTER)
        return min(retry_429_max_sleep, backoff + jitter)
    return max(float(default_sleep), 0.0)


def dump_invalid_output(
    out_dir: str | None,
    stage: str,
    rater_name: str,
    item: str | None,
    payload: Any,
) -> None:
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    ts = int(time.time() * 1000)
    path = os.path.join(out_dir, f"invalid_output_{stage}_{rater_name}_{item or 'NA'}_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def is_skippable_rater_error(exc: Exception) -> bool:
    return "(skip)" in str(exc)


def call_llm_json(
    rater: Rater,
    messages: list[dict[str, str]],
    temperature: float,
    out_dir: str | None = None,
    stage: str = "unknown",
    round_idx: int | None = None,
    item: str | None = None,
) -> dict[str, Any]:
    if rater.provider is None:
        raise RuntimeError(f"[{rater.name}] Missing provider/API key for {stage}")
    last_err = None
    log_path = os.path.join(out_dir, "raw_logs.jsonl") if out_dir else None
    generic_retries = 0
    rate_limit_retries = 0
    timeout_retries = 0
    attempt_idx = 0

    def log(kind: str, **fields: Any) -> None:
        if log_path:
            append_jsonl(
                log_path,
                {
                    "stage": stage,
                    "round": round_idx,
                    "item": item,
                    "rater": rater.name,
                    "attempt": attempt_idx,
                    "kind": kind,
                    **fields,
                },
            )

    while True:
        txt = None
        fixed = None
        try:
            txt = rater.provider.chat(messages, temperature=temperature)
            log("raw", temperature=float(temperature), text=txt[:20000])
            try:
                data = extract_first_json(txt)
            except ValueError as parse_error:
                fixed = _repair_to_strict_json(rater, txt)
                log("fixed", text=fixed[:20000], error_raw_parse=str(parse_error))
                data = extract_first_json(fixed)
                log("fixed_parsed_ok")
            else:
                log("parsed_ok")
            return data
        except Exception as e:
            import requests

            last_err = e
            log("error", error=str(e))
            if out_dir:
                ts = int(time.time() * 1000)
                for kind, content in (("raw", txt), ("fixed", fixed)):
                    if content:
                        filename = f"bad_json_{stage}_{rater.name}_{item or 'NA'}_{kind}_a{attempt_idx}_{ts}.txt"
                        with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as stream:
                            stream.write(content)

            status_code = get_http_status(e)
            if isinstance(e, requests.exceptions.ReadTimeout):
                max_timeout_retries = getattr(
                    rater.provider, "max_timeout_retries", MAX_TIMEOUT_RETRIES
                )
                if timeout_retries >= max_timeout_retries:
                    break
                timeout_retries += 1
                sleep_s = compute_retry_delay_seconds(
                    e,
                    attempt_idx=attempt_idx,
                    default_sleep=RETRY_SLEEP,
                    retry_timeout_base_sleep=getattr(
                        rater.provider, "retry_timeout_base_sleep", RETRY_TIMEOUT_BASE_SLEEP
                    ),
                    retry_timeout_max_sleep=getattr(
                        rater.provider, "retry_timeout_max_sleep", RETRY_TIMEOUT_MAX_SLEEP
                    ),
                )
            elif status_code == 429:
                max_429_retries = getattr(rater.provider, "max_429_retries", MAX_429_RETRIES)
                if rate_limit_retries >= max_429_retries:
                    break
                rate_limit_retries += 1
                sleep_s = compute_retry_delay_seconds(
                    e,
                    attempt_idx=attempt_idx,
                    default_sleep=RETRY_SLEEP,
                    retry_429_base_sleep=getattr(
                        rater.provider, "retry_429_base_sleep", RETRY_429_BASE_SLEEP
                    ),
                    retry_429_max_sleep=getattr(
                        rater.provider, "retry_429_max_sleep", RETRY_429_MAX_SLEEP
                    ),
                )
            else:
                if generic_retries >= MAX_RETRIES:
                    break
                generic_retries += 1
                sleep_s = compute_retry_delay_seconds(
                    e,
                    attempt_idx=attempt_idx,
                    default_sleep=RETRY_SLEEP,
                )

            time.sleep(sleep_s)
            attempt_idx += 1

    if isinstance(last_err, requests.exceptions.ReadTimeout):
        raise RuntimeError(f"[{rater.name}] TIMEOUT (skip): {last_err}") from last_err
    if isinstance(last_err, requests.exceptions.HTTPError):
        status = get_http_status(last_err)
        status_text = f"HTTP {status}" if status is not None else "HTTP ERROR"
        raise RuntimeError(f"[{rater.name}] {status_text} (skip): {last_err}") from last_err
    if isinstance(last_err, requests.exceptions.RequestException):
        raise RuntimeError(f"[{rater.name}] REQUEST ERROR (skip): {last_err}") from last_err

    raise RuntimeError(f"[{rater.name}] failed after retries: {last_err}")


class MockLLMProvider(LLMProvider):
    """Deterministic reviewers for the demo. Reviewer 0 raises a testability
    concern, reviewer 1 overrules clarity without support, and peers reconsider
    testability after reading the discussion prompt.
    """

    def __init__(self, reviewer_index: int = 0) -> None:
        self.reviewer_index = reviewer_index

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        prompt = messages[-1]["content"]
        score = re.search(r"\n需求条目：(.*?)\n需求文本：(.*?)\n\n输出JSON schema", prompt, re.S)
        if score:
            item, text = score.groups()
            return json.dumps(self._review(item, text, revised=False), ensure_ascii=False)

        round_match = re.search(r"圆桌会议第 (\d+) 轮", prompt)
        requirements = dict(
            re.findall(r"^\[Issue\] item=(.*?) type=[UACV] .*\nRequirement: (.*)$", prompt, re.M)
        )
        if not round_match or not requirements:
            raise ValueError("MockLLMProvider expects a scoring or discussion prompt")
        updates = [self._review(item, text, revised=True) for item, text in requirements.items()]
        return json.dumps({"round": int(round_match[1]), "items": updates}, ensure_ascii=False)

    def _review(self, item: str, text: str, *, revised: bool) -> dict[str, Any]:
        reviewer = self.reviewer_index
        # Vary ordinary scores by at most one point. Only selected minority
        # opinions should clear the median-deviation threshold of two.
        scores = {"U": 4, "A": 3 + (len(text) + reviewer) % 2, "C": 4, "V": 4}
        confidences = {"U": 0.88, "A": 0.82, "C": 0.85, "V": 0.9}
        excerpt = text[:65].strip()
        rationales = {
            "U": f"“{excerpt}”描述了主要目标。",
            "A": f"“{excerpt}”的适用范围可以进一步限定。",
            "C": f"“{excerpt}”中未发现直接的逻辑冲突。",
            "V": f"“{excerpt}”可以通过功能演示初步检查。",
        }
        suggestions = dict.fromkeys(scores, "保持不变")
        issues = []
        checks = {
            "new objects": "When an investigator saves a new object, the system shall assign it a unique ID and display it in that investigation within 2s.",
            "flexible configuration": "When an administrator adds a field, the system shall show it on the next case form without a restart.",
            "established standards": "When exporting a record, the system shall validate it against the configured exchange schema and log each failing field.",
            "unavailable": "When the service is unavailable for 60s, the system shall display the offline procedure.",
            "to reconnect": "When connectivity returns, the client shall synchronize pending records within 30s and report any rejected IDs.",
        }
        phrase = next((key for key in checks if key in text), None)
        if revised or (phrase and reviewer == 0):
            evidence = phrase or excerpt
            rewrite = checks.get(
                evidence,
                f"When processing '{excerpt}', the system shall log the outcome within 2s.",
            )
            scores["V"] = 2
            confidences["V"] = 0.96
            reason = "复核同伴证据后确认" if revised else "原文"
            rationales["V"] = f"{reason}“{evidence}”缺少触发条件和输出指标，无法设计验收测试。"
            suggestions["V"] = rewrite
            issues.append({"type": "V", "evidence": evidence, "rewrite": rewrite})
        if not revised and reviewer == 1 and "should" in text.lower():
            scores["U"] = 2
            confidences["U"] = 0.64
            rationales["U"] = "我不喜欢这句话。"
            suggestions["U"] = "再写一次。"
            issues.append({"type": "U", "evidence": "", "rewrite": suggestions["U"]})
        return {
            "item": item,
            "scores": scores,
            "confidences": confidences,
            "rationales": rationales,
            "suggestions": suggestions,
            "issues": issues,
        }
