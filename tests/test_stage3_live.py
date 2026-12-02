"""
Live Stage 3 end-to-end verification against http://127.0.0.1:7860/
Tests pre-scan chat, dual-session isolation, all 4 quick actions, follow-ups,
clear conversation, and existing inference + attention outputs.
"""

from gradio_client import Client, handle_file


def _last_bot_text(chatbot_messages):
    for m in reversed(chatbot_messages):
        if m.get("role") == "assistant":
            return m.get("content", "")
    return ""


def main():
    client_a = Client("http://127.0.0.1:7860/")
    client_b = Client("http://127.0.0.1:7860/")

    # 1. Chat before scan is analyzed
    _, pre_hist = client_a.predict("Summarize this scan", None, 0, 0, False, False, api_name="/_chat_turn")
    pre_reply = _last_bot_text(pre_hist).lower()
    assert any(k in pre_reply for k in ("no chest x-ray", "upload", "analyzed")), f"Unexpected pre-scan reply: {pre_reply}"
    print("[PASS] 1. Chat before scan analyzed")

    # 2. Analyze example1.png in Session A and example2.jpg in Session B
    res_a = client_a.predict(handle_file("examples/example1.png"), 60, 0, 0, True, True, api_name="/_run_all_logic")
    res_b = client_b.predict(handle_file("examples/example2.jpg"), 60, 0, 0, True, True, api_name="/_run_all_logic")
    assert len(res_a[0]["choices"]) > 10
    assert res_a[5]["data"][0][0] == "Cardiomegaly"
    assert res_b[5]["data"][0][0] == "No Findings"
    print("[PASS] 2. Inference + attention outputs on Session A (example1) and Session B (example2)")

    # 3. Verify Session Isolation in Companion Chat
    _, hist_a = client_a.predict("Show classification scores", 0, 0, 0, True, True, api_name="/_chat_turn")
    _, hist_b = client_b.predict("Show classification scores", 0, 0, 0, True, True, api_name="/_chat_turn")
    reply_a = _last_bot_text(hist_a)
    reply_b = _last_bot_text(hist_b)
    assert "69.9%" in reply_a and "95.7%" not in reply_a
    assert "95.7%" in reply_b and "69.9%" not in reply_b
    print("[PASS] 3. Multi-session isolation verified (no cross-session leakage)")

    # 4. All 4 Quick Actions on Session A
    for prompt, expected_any in [
        ("Explain my generated report.", ("lungs", "report", "generated")),
        ("Check report vs classification.", ("inconsist", "contradict", "69.9%", "consistency")),
        ("Explain medical terminology in this scan.", ("cardiomegaly", "edema", "effusion", "terminology")),
        ("Explain attention visualization.", ("attention", "patch", "1024", "32")),
    ]:
        _, hist_a = client_a.predict(prompt, 0, 0, 0, True, True, api_name="/_chat_turn")
        txt = _last_bot_text(hist_a).lower()
        assert any(e in txt for e in expected_any), f"Prompt '{prompt}' missing {expected_any} in: {txt}"
    print("[PASS] 4. All 4 quick-action prompts verified")

    # 5. Follow-up question
    _, hist_a = client_a.predict("What are the disease scores again?", 0, 0, 0, True, True, api_name="/_chat_turn")
    assert "69.9%" in _last_bot_text(hist_a)
    print("[PASS] 5. Follow-up question verified")

    # 6. Clear conversation
    _, cleared_hist = client_a.predict(api_name="/_clear_chat")
    assert len(cleared_hist) == 1 and "Scan analysis complete" in cleared_hist[0]["content"]
    print("[PASS] 6. Clear conversation verified")
    print("ALL LIVE STAGE 3 TESTS PASSED")


if __name__ == "__main__":
    main()
