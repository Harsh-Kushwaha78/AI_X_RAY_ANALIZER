"""
Live Gemini API verification for RadiologyCompanion (never prints API key).
Tests:
1. Configuration loaded from .env
2. Real Gemini API request + tool calling on example1.png scan context
3. Follow-up question using conversation history
4. Missing-key offline fallback
"""

from agent.companion import AgentConfig, RadiologyCompanion


def main():
    cfg = AgentConfig.from_env()
    print("LLM configured:", cfg.is_llm_configured)
    print("Base URL:", cfg.base_url)
    print("Model:", cfg.model)
    print("Timeout:", cfg.timeout_seconds)
    assert cfg.is_llm_configured, "Expected CXR_AGENT_API_KEY in .env"

    comp = RadiologyCompanion(cfg)

    # Real example1.png context from Stage 1/4
    example1_ctx = {
        "report_text": (
            "The lungs are clear. The cardiomediac silhouette is normal in size with mild pulmonary "
            "vascular congestion and pleural effusion unchanged, no pneumothorax or focal consolidation "
            "concerning for pneumonia identified on the lateral view from ___."
        ),
        "word_count": 38,
        "token_count": 48,
        "max_new_tokens": 60,
        "eos_reached": False,
        "words": ["The", "lungs", "are", "clear", "."],
        "word2tok": [0, 1, 2, 3, 4],
        "img_token_len": 1024,
        "classification_scores": [
            ("Cardiomegaly", 0.6991),
            ("No Findings", 0.6988),
            ("Atelectasis", 0.3541),
            ("Consolidation", 0.3411),
            ("Pleural Effusion", 0.1828),
            ("Edema", 0.1114),
        ],
    }

    # 1. Real tool-calling turn on example1.png
    res1 = comp.respond(
        "Check the generated report against the classification scores for this scan and list any inconsistencies.",
        chat_history=[],
        analysis_ctx=example1_ctx,
    )
    print("\n--- Turn 1 ---")
    print("Mode:", res1["mode"], "| Error:", res1["error"])
    print("API calls made:", res1["api_calls_made"], "| Tools called:", res1["tool_calls_made"])
    print("Reply preview:", res1["reply"][:350])
    assert res1["mode"] == "llm", f"Expected llm mode, got {res1}"
    assert res1["api_calls_made"] <= 2, f"Expected <= 2 API calls, got {res1['api_calls_made']}"

    # 2. Follow-up question using same scan context
    history = [
        {"role": "user", "content": "Check the generated report against the classification scores for this scan and list any inconsistencies."},
        {"role": "assistant", "content": res1["reply"]},
    ]
    res2 = comp.respond(
        "Based on those scores, what is the highest probability disease and why shouldn't I treat it as a final diagnosis?",
        chat_history=history,
        analysis_ctx=example1_ctx,
    )
    print("\n--- Turn 2 (Follow-up) ---")
    print("Mode:", res2["mode"], "| Error:", res2["error"])
    print("API calls made:", res2["api_calls_made"], "| Tools called:", res2["tool_calls_made"])
    print("Reply preview:", res2["reply"][:350])
    assert res2["mode"] == "llm", f"Expected llm mode on follow-up, got {res2}"
    assert res2["api_calls_made"] == 1, f"Expected 1 API call on follow-up, got {res2['api_calls_made']}"

    # 3. Missing-key offline fallback
    offline_comp = RadiologyCompanion(AgentConfig(api_key=""))
    res_off = offline_comp.respond("Show classification scores", analysis_ctx=example1_ctx)
    assert res_off["mode"] == "offline" and "Cardiomegaly" in res_off["reply"]
    print("\n[PASS] Missing-key offline fallback verified")
    print("ALL LIVE GEMINI TESTS PASSED")


if __name__ == "__main__":
    main()
