"""
Stage 2 unit tests for agent/companion.py (no paid API calls required).
"""

import json
import os
from unittest.mock import patch

import httpx
import torch

from agent.companion import (
    REGISTERED_TOOLS,
    SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    AgentConfig,
    RadiologyCompanion,
)


class _FakeResp:
    def __init__(self, status_code=200, payload=None, raw_exc=None):
        self.status_code = status_code
        self._payload = payload
        self._raw_exc = raw_exc

    def json(self):
        if self._raw_exc:
            raise self._raw_exc
        return self._payload


def _sample_ctx():
    return {
        "report_text": "The lungs are clear. There is mild cardiomegaly.",
        "word_count": 8,
        "token_count": 10,
        "max_new_tokens": 60,
        "eos_reached": False,
        "words": ["The", "lungs", "are", "clear", ".", "There", "is", "mild", "cardiomegaly", "."],
        "word2tok": list(range(10)),
        "img_token_len": 1024,
        "classification_scores": [
            ("Cardiomegaly", 0.72),
            ("No Findings", 0.45),
            ("Atelectasis", 0.20),
            ("Consolidation", 0.15),
            ("Pleural Effusion", 0.10),
            ("Edema", 0.08),
        ],
    }


def test_api_configuration():
    with patch.dict(
        os.environ,
        {
            "CXR_AGENT_API_KEY": "test-key-123",
            "CXR_AGENT_BASE_URL": "https://openrouter.ai/api/v1/",
            "CXR_AGENT_MODEL": "anthropic/claude-3.5-sonnet",
            "CXR_AGENT_TIMEOUT": "15",
        },
        clear=False,
    ):
        cfg = AgentConfig.from_env()
        assert cfg.is_llm_configured is True
        assert cfg.base_url == "https://openrouter.ai/api/v1"
        assert cfg.model == "anthropic/claude-3.5-sonnet"
        assert cfg.timeout_seconds == 15.0

    with patch.dict(os.environ, {"CXR_AGENT_API_KEY": ""}, clear=False):
        cfg_off = AgentConfig.from_env()
        assert cfg_off.is_llm_configured is False
    print("[PASS] test_api_configuration")


def test_tool_registration_and_validation():
    assert REGISTERED_TOOLS == {
        "get_generated_report",
        "get_classification_scores",
        "compare_report_and_classification",
        "get_attention_summary",
        "explain_medical_term",
        "build_structured_summary",
    }
    assert len(TOOL_SCHEMAS) == 6

    comp = RadiologyCompanion(AgentConfig(api_key=""))
    ctx = _sample_ctx()
    attn = ((torch.full((1, 12, 1024, 1024), 1.0 / 1024.0),),)

    # Unregistered tool rejected
    assert comp.dispatch_tool("delete_database", {}, ctx)["status"] == "error"
    # Malformed JSON rejected
    assert comp.dispatch_tool("explain_medical_term", "{bad json", ctx)["status"] == "invalid_arguments"
    # Missing/empty term rejected
    assert comp.dispatch_tool("explain_medical_term", {"term": "  "}, ctx)["status"] == "invalid_arguments"
    # Bool passed as int rejected
    assert comp.dispatch_tool("get_attention_summary", {"selected_word_idx": True}, ctx, attn)["status"] == "invalid_arguments"
    # Valid dispatches
    assert comp.dispatch_tool("get_classification_scores", "{}", ctx)["highest_label"] == "Cardiomegaly"
    assert comp.dispatch_tool("get_attention_summary", {"selected_word_idx": 0}, ctx, attn)["status"] == "ok"
    print("[PASS] test_tool_registration_and_validation")


def test_mocked_tool_calling_and_conversation_history():
    captured_requests = []

    def fake_post(url, headers, json: dict, timeout: float):
        captured_requests.append({"url": url, "headers": headers, "payload": json, "timeout": timeout})
        if len(captured_requests) == 1:
            return _FakeResp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c1", "function": {"name": "get_classification_scores", "arguments": "{}"}}
                                ],
                            }
                        }
                    ]
                },
            )
        return _FakeResp(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The classifier's highest sigmoid score is Cardiomegaly at 72.0%. Please consult a clinician.",
                        }
                    }
                ]
            },
        )

    cfg = AgentConfig(api_key="sk-mock", base_url="https://openrouter.ai/api/v1", model="openai/gpt-4o-mini")
    comp = RadiologyCompanion(cfg, http_post=fake_post)
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    res = comp.respond("What are the scores?", chat_history=history, analysis_ctx=_sample_ctx())

    assert res["mode"] == "llm"
    assert res["tool_calls_made"] == ["get_classification_scores"]
    assert "72.0%" in res["reply"]
    assert captured_requests[0]["payload"]["messages"][0]["role"] == "system"
    assert captured_requests[0]["payload"]["messages"][1]["content"] == "Hi"
    print("[PASS] test_mocked_tool_calling_and_conversation_history")


def test_tool_call_limit_prevents_infinite_loop():
    calls = 0

    def looping_post(url, headers, json: dict, timeout: float):
        nonlocal calls
        calls += 1
        if "tools" in json:
            return _FakeResp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": f"c{calls}_1", "function": {"name": "get_generated_report", "arguments": "{}"}},
                                    {"id": f"c{calls}_2", "function": {"name": "get_classification_scores", "arguments": "{}"}},
                                ],
                            }
                        }
                    ]
                },
            )
        return _FakeResp(200, {"choices": [{"message": {"role": "assistant", "content": "Bounded summary."}}]})

    cfg = AgentConfig(api_key="sk-mock", max_tool_rounds=3, max_tool_calls_per_turn=3)
    comp = RadiologyCompanion(cfg, http_post=looping_post)
    res = comp.respond("Loop test", analysis_ctx=_sample_ctx())
    assert res["mode"] == "llm"
    assert len(res["tool_calls_made"]) == 3
    assert res["reply"] == "Bounded summary."
    print("[PASS] test_tool_call_limit_prevents_infinite_loop")


def test_api_failures_and_timeouts():
    cfg = AgentConfig(api_key="sk-mock", timeout_seconds=5.0)
    ctx = _sample_ctx()

    # Timeout
    comp_to = RadiologyCompanion(cfg, http_post=lambda *a, **k: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")))
    r1 = comp_to.respond("Summarize scan", analysis_ctx=ctx)
    assert r1["mode"] == "error_fallback" and r1["error"] is not None
    assert "Cardiomegaly 72.0%" in r1["reply"]

    # Rate limit 429
    comp_429 = RadiologyCompanion(cfg, http_post=lambda *a, **k: _FakeResp(429, {}))
    r2 = comp_429.respond("Show scores", analysis_ctx=ctx)
    assert r2["mode"] == "error_fallback" and "429" in r2["error"]

    # Invalid JSON
    comp_bad = RadiologyCompanion(cfg, http_post=lambda *a, **k: _FakeResp(200, raw_exc=json.JSONDecodeError("bad", "", 0)))
    r3 = comp_bad.respond("Show report", analysis_ctx=ctx)
    assert r3["mode"] == "error_fallback" and "Invalid JSON" in r3["error"]
    print("[PASS] test_api_failures_and_timeouts")


def test_offline_mode_and_missing_scan():
    comp = RadiologyCompanion(AgentConfig(api_key=""))
    # Missing scan
    r_none = comp.respond("Summarize this scan", analysis_ctx=None)
    assert r_none["mode"] == "offline"
    assert "Offline Mode – Local AI Tools Active" in r_none["reply"]
    assert "No chest X-ray has been analyzed" in r_none["reply"]

    # Glossary works offline without scan
    r_term = comp.respond("Explain cardiomegaly", analysis_ctx=None)
    assert r_term["mode"] == "offline"
    assert "Cardiomegaly" in r_term["reply"]

    # Full scan queries offline
    ctx = _sample_ctx()
    assert "72.0%" in comp.respond("Show classification scores", analysis_ctx=ctx)["reply"]
    assert "inconsisten" in comp.respond("Compare inconsistencies", analysis_ctx=ctx)["reply"].lower()
    print("[PASS] test_offline_mode_and_missing_scan")


def test_grounding_prompt():
    lower = SYSTEM_PROMPT.lower()
    assert "not a radiologist" in lower
    assert "never invent" in lower
    assert "never claim that attention maps" in lower
    assert "distinguish model-generated outputs" in lower
    print("[PASS] test_grounding_prompt")


def test_rate_limit_fast_fallback():
    # Any HTTP 429 switches immediately to offline mode without retrying or exposing internal errors
    calls_429 = 0

    def rate_limit_429(url, headers, json: dict, timeout: float):
        nonlocal calls_429
        calls_429 += 1
        r = _FakeResp(429, {})
        r.text = '{"error":{"code":429,"details":[{"retryDelay":"5s"}]}}'
        return r

    comp = RadiologyCompanion(AgentConfig(api_key="sk-mock-secret"), http_post=rate_limit_429)
    res = comp.respond("Explain report", analysis_ctx=_sample_ctx())
    assert res["mode"] == "error_fallback" and calls_429 == 1
    assert "Offline Mode – Local AI Tools Active" in res["reply"]
    assert "429" not in res["reply"] and "sk-mock-secret" not in res["reply"]
    print("[PASS] test_rate_limit_fast_fallback")


def test_single_call_with_preinjected_context():
    def one_shot_post(url, headers, json: dict, timeout: float):
        sys_msg = json["messages"][0]["content"]
        assert "[CURRENT_SCAN_CONTEXT]" in sys_msg
        assert "Cardiomegaly" in sys_msg and "72.0%" in sys_msg
        return _FakeResp(
            200,
            {"choices": [{"message": {"role": "assistant", "content": "Cardiomegaly is 72.0%."}}]},
        )

    comp = RadiologyCompanion(AgentConfig(api_key="sk-mock"), http_post=one_shot_post)
    res = comp.respond("What is the highest score?", analysis_ctx=_sample_ctx())
    assert res["mode"] == "llm"
    assert res["api_calls_made"] == 1
    assert res["tool_calls_made"] == []
    print("[PASS] test_single_call_with_preinjected_context")


def test_offline_conversational_scenarios():
    comp = RadiologyCompanion(AgentConfig(api_key=""))
    ctx = _sample_ctx()

    # 1. "Am I fine or not?" (with scan & without scan)
    r_fine = comp.respond("Am I fine or not?", analysis_ctx=ctx)
    assert r_fine["mode"] == "offline"
    assert "cannot determine whether you are fine" in r_fine["reply"].lower()
    assert "not a medical diagnostic tool" in r_fine["reply"].lower() or "not** a medical diagnostic tool" in r_fine["reply"].lower()
    assert "72.0%" in r_fine["reply"]

    r_fine_noscan = comp.respond("Am I fine or not?", analysis_ctx=None)
    assert "cannot determine whether you are fine" in r_fine_noscan["reply"].lower()

    # 2. "Explain my report."
    r_rep = comp.respond("Explain my report.", analysis_ctx=ctx)
    assert "get_generated_report" in r_rep["tool_calls_made"]
    assert "The lungs are clear." in r_rep["reply"]

    # 3. "Are these results contradictory?"
    r_cmp = comp.respond("Are these results contradictory?", analysis_ctx=ctx)
    assert r_cmp["tool_calls_made"] == ["compare_report_and_classification"]
    assert "Consistency Check" in r_cmp["reply"]

    # 4. "What does 76.2% Cardiomegaly mean?"
    r_term = comp.respond("What does 76.2% Cardiomegaly mean?", analysis_ctx=ctx)
    assert "explain_medical_term" in r_term["tool_calls_made"]
    assert "enlarged heart" in r_term["reply"].lower()
    assert "76.2%" in r_term["reply"] and "72.0%" in r_term["reply"]

    # 5. Missing scan context
    r_miss = comp.respond("Summarize this scan", analysis_ctx=None)
    assert "No chest X-ray has been analyzed" in r_miss["reply"]
    print("[PASS] test_offline_conversational_scenarios")


if __name__ == "__main__":
    test_api_configuration()
    test_tool_registration_and_validation()
    test_mocked_tool_calling_and_conversation_history()
    test_tool_call_limit_prevents_infinite_loop()
    test_api_failures_and_timeouts()
    test_offline_mode_and_missing_scan()
    test_grounding_prompt()
    test_rate_limit_fast_fallback()
    test_single_call_with_preinjected_context()
    test_offline_conversational_scenarios()
    print("ALL STAGE 2 TESTS PASSED")
