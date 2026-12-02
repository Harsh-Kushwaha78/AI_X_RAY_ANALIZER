"""
Stage 4 Final End-to-End Regression, Isolation, and Stability Suite
against the live Gradio server at http://127.0.0.1:7860/.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

from gradio_client import Client, handle_file


def _last_bot(hist):
    for m in reversed(hist):
        if m.get("role") == "assistant":
            return m.get("content", "")
    return ""


def main():
    print("CXR_AGENT_API_KEY configured:", bool(os.environ.get("CXR_AGENT_API_KEY", "").strip()))

    client_a = Client("http://127.0.0.1:7860/")
    client_b = Client("http://127.0.0.1:7860/")

    # 1. Sample loader regression
    sample_img, sample_msg = client_a.predict(api_name="/_load_sample_from_examples")
    assert sample_img and "Loaded:" in sample_msg, f"Sample loader failed: {sample_msg}"
    print(f"[PASS] 1. Sample loader ({sample_msg})")

    # 2. Pre-scan chat & unknown medical term
    _, h_pre = client_a.predict("Summarize this scan", None, 0, 0, False, False, api_name="/_chat_turn")
    assert any(k in _last_bot(h_pre).lower() for k in ("no chest x-ray", "upload", "analyzed"))

    _, h_unk = client_a.predict("Explain xyzzy_nonexistent_term", None, 0, 0, False, False, api_name="/_chat_turn")
    assert any(k in _last_bot(h_unk).lower() for k in ("not found", "xyzzy_nonexistent_term", "not a recognized", "unfamiliar"))
    print("[PASS] 2. Missing scan context & unknown term handling")

    # 3. Analyze example1.png (Session A) and example2.jpg (Session B)
    res_a = client_a.predict(handle_file("examples/example1.png"), 60, 0, 0, True, True, api_name="/_run_all_logic")
    res_b = client_b.predict(handle_file("examples/example2.jpg"), 60, 0, 0, True, True, api_name="/_run_all_logic")
    assert res_a[5]["data"][0][0] == "Cardiomegaly"
    assert res_b[5]["data"][0][0] == "No Findings"
    print("[PASS] 3. Dual-session inference & 6-class outputs")

    # 4. Word-level attention control update regression (/_update_wrapper)
    overlay_upd, hm_upd, html_upd = client_a.predict(1, 2, 3, False, False, api_name="/_update_wrapper")
    assert overlay_upd and hm_upd and "<span" in html_upd
    print("[PASS] 4. Word-level attention controls (layer=2, head=3, word=1)")

    # 5. All agent capabilities + latency check
    t0 = time.perf_counter()
    for prompt, expected_any in [
        ("Explain my generated report.", ("lungs", "report", "generated")),
        ("Show classification scores", ("69.9%", "cardiomegaly")),
        ("Check report vs classification.", ("inconsist", "contradict", "69.9%", "consistency")),
        ("Explain medical terminology in this scan.", ("cardiomegaly", "edema", "effusion", "terminology")),
        ("Explain attention visualization.", ("attention", "patch", "1024", "32")),
        ("What is the highest score again?", ("cardiomegaly", "69.9%")),
    ]:
        _, hist_a = client_a.predict(prompt, 0, 0, 0, True, True, api_name="/_chat_turn")
        bot_txt = _last_bot(hist_a).lower()
        assert any(e in bot_txt for e in expected_any), f"Missing {expected_any} for prompt '{prompt}': {bot_txt}"
    dt = time.perf_counter() - t0
    print(f"[PASS] 5. All agent capabilities ({dt:.2f}s for 6 turns)")

    # 6. Concurrent dual-session chat & strict session isolation
    def ask_a():
        return client_a.predict("Show classification scores", 0, 0, 0, True, True, api_name="/_chat_turn")

    def ask_b():
        return client_b.predict("Show classification scores", 0, 0, 0, True, True, api_name="/_chat_turn")

    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(ask_a)
        fb = pool.submit(ask_b)
        _, ha_conc = fa.result(timeout=60)
        _, hb_conc = fb.result(timeout=60)

    assert "69.9%" in _last_bot(ha_conc) and "95.7%" not in _last_bot(ha_conc)
    assert "95.7%" in _last_bot(hb_conc) and "69.9%" not in _last_bot(hb_conc)
    print("[PASS] 6. Concurrent requests & dual-session isolation")

    # 7. Clear Session A does not affect Session B
    _, cleared_a = client_a.predict(api_name="/_clear_chat")
    assert len(cleared_a) == 1
    _, hb_after = client_b.predict("Explain my generated report.", 0, 0, 0, True, True, api_name="/_chat_turn")
    assert "clear" in _last_bot(hb_after).lower()
    print("[PASS] 7. Clear Session A leaves Session B intact")

    # 8. New scan context reset in Session A (example5.png)
    res_a2 = client_a.predict(handle_file("examples/example5.png"), 60, 0, 0, True, True, api_name="/_run_all_logic")
    assert res_a2[5]["data"][0][0] == "Edema"
    _, ha_new = client_a.predict("Show classification scores", 0, 0, 0, True, True, api_name="/_chat_turn")
    assert "75.2%" in _last_bot(ha_new) and "69.9%" not in _last_bot(ha_new)
    print("[PASS] 8. New scan context reset verified (example1 -> example5)")
    print("ALL STAGE 4 E2E TESTS PASSED")


if __name__ == "__main__":
    main()
