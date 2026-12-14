"""Recover model responses and validate scoring payloads."""

import ast
import json
import re
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from .llm_client import Rater

Dimension = Literal["U", "A", "C", "V"]
Likert = Annotated[int, Field(ge=1, le=5)]
Confidence = Annotated[float, Field(ge=0, le=1)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class IssueSchema(_StrictModel):
    type: Dimension
    evidence: str
    rewrite: str


class ScoringPayloadSchema(_StrictModel):
    """Opt-in strict contract for new responses. Historical scores use validate_scoring_payload."""

    item: str = Field(min_length=1)
    scores: dict[Dimension, Likert] = Field(min_length=4)
    confidences: dict[Dimension, Confidence] = Field(min_length=4)
    rationales: dict[Dimension, str] = Field(min_length=4)
    suggestions: dict[Dimension, str] = Field(min_length=4)
    issues: list[IssueSchema]


class RoundtableRevisionSchema(_StrictModel):
    round: int = Field(ge=1)
    items: list[ScoringPayloadSchema] = Field(min_length=1)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _strip_code_fence(s: str) -> str:
    s = (s or "").strip()
    m = _JSON_FENCE_RE.search(s)
    if m:
        return m.group(1).strip()
    return s


def _extract_balanced_json(s: str) -> str:
    """
    Extract the first balanced JSON-like span starting from the first '{' or '['.
    If unclosed (model output truncated), return span to end and auto-close braces/brackets.
    This function ignores braces/brackets inside string literals.
    """
    i0 = None
    for i, ch in enumerate(s):
        if ch in "{[":
            i0 = i
            break
    if i0 is None:
        raise ValueError("No JSON start '{' or '[' found.")

    stack: list[str] = []
    in_str = False
    esc = False

    pairs = {"{": "}", "[": "]"}
    closers = set(pairs.values())

    for j in range(i0, len(s)):
        ch = s[j]

        if in_str:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = False
            continue

        # not in string
        if ch == '"':
            in_str = True
            continue

        if ch in pairs:
            stack.append(ch)
            continue

        if ch in closers:
            if stack and pairs.get(stack[-1]) == ch:
                stack.pop()
                if not stack:
                    return s[i0 : j + 1]
            else:
                # mismatched closer, ignore
                continue

    # If we reached end and still unclosed, we assume truncation; auto-close
    span = s[i0:]
    if stack:
        span += "".join(pairs[o] for o in reversed(stack))
    return span


def _normalize_fullwidth_punct_outside_ascii_strings(s: str) -> str:
    """
    只在 ASCII 双引号字符串之外替换全角标点，避免破坏字符串内容。
    """
    mapping = dict(zip("：，｛｝［］‘’＂", ":,{}[]''\"", strict=True))
    out = []
    closing = None
    escaped = False
    for ch in s:
        if closing:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == closing:
                ch = '"'
                closing = None
        elif ch in ('"', "“", "＂"):
            closing = "”" if ch == "“" else ch
            ch = '"'
        else:
            ch = mapping.get(ch, ch)
        out.append(ch)
    return "".join(out)


def _escape_unescaped_quotes_in_ascii_strings(s: str) -> str:
    """
    修复“字符串值内部出现未转义的 ASCII 双引号”的情况。
    规则：在字符串内遇到 `"` 时，如果它后面不是 : , } ]（可跳过空白），则视为内容引号，转义成 \\"
    """
    out = []
    in_str = False
    esc = False
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]

        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
                esc = False
            i += 1
            continue

        # in string
        if esc:
            out.append(ch)
            esc = False
            i += 1
            continue

        if ch == "\\":
            out.append(ch)
            esc = True
            i += 1
            continue

        if ch == '"':
            # look ahead to decide closing vs inner quote
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            if j == n or s[j] in ":,}]":
                # closing quote
                out.append(ch)
                in_str = False
            else:
                # inner quote -> escape it
                out.append('\\"')
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def extract_first_json(text: str) -> dict[str, Any]:
    """Recover one object, or wrap a list of revisions in an items object."""
    s = _normalize_fullwidth_punct_outside_ascii_strings(_strip_code_fence(text))

    # Try multiple candidate starts to avoid picking '{' from explanation text.
    # But never fall back to nested objects inside an earlier outer candidate:
    # if the outer payload is malformed, we want repair/retry, not "scores" only.
    starts = [m.start() for m in re.finditer(r"[\{\[]", s)]
    if not starts:
        raise ValueError("No JSON start found in model output.")

    last_err = None
    tried_spans: list[tuple[int, int]] = []
    for idx in starts[:50]:  # cap to avoid pathological long texts
        if any(lo <= idx < hi for lo, hi in tried_spans):
            continue
        try:
            span = _extract_balanced_json(s[idx:])
            tried_spans.append((idx, idx + len(span)))
            try:
                obj = json.loads(span)
            except json.JSONDecodeError:
                span = re.sub(r",\s*([}\]])", r"\1", span)
                try:
                    obj = json.loads(_escape_unescaped_quotes_in_ascii_strings(span))
                except json.JSONDecodeError:
                    # Retain the literal fallback for responses with single-quoted keys.
                    literal = re.sub(r"\bnull\b", "None", span, flags=re.I)
                    literal = re.sub(r"\btrue\b", "True", literal, flags=re.I)
                    literal = re.sub(r"\bfalse\b", "False", literal, flags=re.I)
                    obj = ast.literal_eval(literal)

            if isinstance(obj, dict):
                return obj
            # If top-level is a list (some models output items array directly), wrap it.
            if isinstance(obj, list):
                return {"items": obj}
            raise ValueError(f"Top-level parsed value is not an object: {type(obj)}")

        except (SyntaxError, ValueError) as e:
            last_err = e
            continue

    raise ValueError(f"Failed to parse JSON from model output. Last error: {last_err}")


def _repair_to_strict_json(rater: "Rater", bad_text: str) -> str:
    fix_messages = [
        {
            "role": "system",
            "content": "你是严格JSON修复器。你只负责把输入文本转换为严格可解析的JSON。禁止输出除JSON之外的任何字符。",
        },
        {
            "role": "user",
            "content": "把下面文本修复为严格JSON（双引号、无尾逗号、无注释、无代码块）。只输出JSON：\n\n"
            + (bad_text or ""),
        },
    ]
    if rater.provider is None:
        raise RuntimeError(f"[{rater.name}] Missing provider for JSON repair")
    return rater.provider.chat(fix_messages, temperature=0.0)


def validate_scoring_payload(data: Any, rater_name: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise RuntimeError(f"[{rater_name}] INVALID OUTPUT (skip): payload is not a JSON object")
    if "scores" not in data or "confidences" not in data:
        raise RuntimeError(f"[{rater_name}] INVALID OUTPUT (skip): missing scores/confidences")
    if not isinstance(data["scores"], dict) or not isinstance(data["confidences"], dict):
        raise RuntimeError(
            f"[{rater_name}] INVALID OUTPUT (skip): scores/confidences must be objects"
        )
    for sdim in ["U", "A", "C", "V"]:
        if sdim not in data["scores"] or sdim not in data["confidences"]:
            raise RuntimeError(f"[{rater_name}] INVALID OUTPUT (skip): missing {sdim}")
    return data
