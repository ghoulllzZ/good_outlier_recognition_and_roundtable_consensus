import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from req_roundtable.json_repair import (
    RoundtableRevisionSchema,
    ScoringPayloadSchema,
    extract_first_json,
    validate_scoring_payload,
)
from req_roundtable.llm_client import Rater, call_llm_json
from req_roundtable.scoring import score_requirement


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('Answer: ```json\n{"x": 3}\n``` ignored', {"x": 3}),
        ('{"x": "keep ] } and ,}"} trailing {"x": 5}', {"x": "keep ] } and ,}"}),
        (
            "｛“item”：“R1”，“issues”：［］，“text”：“范围：甲，乙”｝",
            {"item": "R1", "issues": [], "text": "范围：甲，乙"},
        ),
        (
            '{"why"："指标“正常”，阈值：100"，"ok"：true}',
            {"why": "指标“正常”，阈值：100", "ok": True},
        ),
        ('{"text":"Use "fast" mode", "id":1}', {"text": 'Use "fast" mode', "id": 1}),
        ('[{"item": "R1",},]', {"items": [{"item": "R1"}]}),
        ("{'ok': true, 'missing': null}", {"ok": True, "missing": None}),
        ('{"a": [{"b": 1}', {"a": [{"b": 1}]}),
    ],
)
def test_recover_response(response, expected):
    assert extract_first_json(response) == expected


@pytest.mark.parametrize("text", ["not JSON", '{"scores":{"U":4}, "broken":}', '{"missing": }'])
def test_malformed_outer_object_never_returns_inner_scores(text):
    with pytest.raises(ValueError):
        extract_first_json(text)


def test_provider_repairs_once_and_logs(tmp_path):
    provider = Mock()
    provider.chat.side_effect = ["no object", '{"valid":true}']
    result = call_llm_json(Rater("fake", provider), [], 0.2, out_dir=str(tmp_path))
    assert result == {"valid": True}
    assert provider.chat.call_count == 2
    assert provider.chat.call_args.kwargs["temperature"] == 0
    lines = (tmp_path / "raw_logs.jsonl").read_text(encoding="utf8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["raw", "fixed", "fixed_parsed_ok"]


@pytest.fixture
def payload():
    return {
        "item": "R1",
        "scores": dict.fromkeys("UACV", 3),
        "confidences": dict.fromkeys("UACV", 0.9),
        "rationales": dict.fromkeys("UACV", "reason"),
        "suggestions": dict.fromkeys("UACV", "suggestion"),
        "issues": [{"type": "A", "evidence": "soon", "rewrite": "within 5s"}],
    }


def test_strict_contracts(payload):
    assert ScoringPayloadSchema.model_validate(payload).model_dump() == payload
    revision = RoundtableRevisionSchema.model_validate({"round": 1, "items": [payload]})
    assert revision.items[0].scores["C"] == 3
    for bad in (
        {"round": 0, "items": [payload]},
        {"round": 1, "items": []},
        {"round": 1, "items": [{"item": "R1"}]},
    ):
        with pytest.raises(ValidationError):
            RoundtableRevisionSchema.model_validate(bad)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scores", 0),
        ("scores", 6),
        ("scores", "4"),
        ("scores", True),
        ("confidences", -0.1),
        ("confidences", 1.1),
    ],
)
def test_strict_ranges_are_opt_in(payload, field, value):
    payload[field]["U"] = value
    with pytest.raises(ValidationError):
        ScoringPayloadSchema.model_validate(payload)
    assert validate_scoring_payload(payload, "legacy") is payload


def test_missing_dimension_and_invalid_issue(payload):
    payload["issues"][0]["type"] = "X"
    with pytest.raises(ValidationError):
        ScoringPayloadSchema.model_validate(payload)
    payload["issues"] = []
    del payload["scores"]["V"]
    with pytest.raises(ValidationError):
        ScoringPayloadSchema.model_validate(payload)
    with pytest.raises(RuntimeError, match="missing V"):
        validate_scoring_payload(payload, "fake")


def test_alias_and_item_selection():
    dims = ["Understandable", "无歧义", "Correctness", "Verifiable"]
    provider = Mock()
    provider.chat.return_value = json.dumps(
        {
            "result": {
                "items": [
                    {"item": "R2"},
                    {
                        "item": "R01",
                        "score": dict.fromkeys(dims, 4),
                        "confidence": dict.fromkeys(dims, 0.7),
                    },
                ]
            }
        }
    )
    result = score_requirement(Rater("fake", provider), "R1", "Example")
    assert result["scores"] == dict.fromkeys("UACV", 4)
    assert result["confidences"] == dict.fromkeys("UACV", 0.7)
