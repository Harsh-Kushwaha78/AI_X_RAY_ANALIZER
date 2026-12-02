"""
Stage 1 tests for agent/tools.py:
1. Missing context and bounds-validation edge cases.
2. Negation / uncertainty / contradiction detection.
3. End-to-end tool execution using real model outputs on examples/example1.png and examples/example2.jpg.
"""

import torch
from PIL import Image

from agent.tools import (
    build_structured_summary,
    compare_report_and_classification,
    explain_medical_term,
    get_attention_summary,
    get_classification_scores,
    get_generated_report,
)


def test_missing_context_and_bounds():
    assert get_generated_report(None)["status"] == "no_scan_analyzed"
    assert get_classification_scores({})["status"] == "no_scan_analyzed"
    assert compare_report_and_classification(None)["status"] == "no_scan_analyzed"
    assert build_structured_summary(None)["status"] == "no_scan_analyzed"

    assert get_attention_summary(0, None, None, None)["status"] == "no_attention_available"
    dummy_attn = ((torch.zeros(1, 12, 1024, 1024),),)
    assert get_attention_summary(5, dummy_attn, ["The"], [0])["status"] == "invalid_index"
    assert get_attention_summary(0, dummy_attn, ["The"], [0], layer=99, mean_layers=False)["status"] == "invalid_index"
    assert get_attention_summary(0, dummy_attn, ["The"], [0], head=99, mean_heads=False)["status"] == "invalid_index"

    assert explain_medical_term("atelectasis")["found"] is True
    assert explain_medical_term("unknown_xyz_term")["found"] is False
    print("[PASS] test_missing_context_and_bounds")


def test_negation_and_contradiction_logic():
    ctx = {
        "report_text": "The lungs are clear. There is no pleural effusion. There may be mild pulmonary edema.",
        "word_count": 14,
        "token_count": 16,
        "max_new_tokens": 60,
        "eos_reached": False,
        "classification_scores": [
            ("No Findings", 0.70),
            ("Pleural Effusion", 0.62),
            ("Edema", 0.55),
            ("Cardiomegaly", 0.15),
            ("Consolidation", 0.10),
            ("Atelectasis", 0.08),
        ],
    }
    cmp_res = compare_report_and_classification(ctx)
    assert cmp_res["status"] == "ok"
    joined = " ".join(cmp_res["inconsistencies"])
    assert "Internal report contradiction" in joined
    assert "Multi-label classifier overlap" in joined
    assert "Cross-model divergence for Pleural Effusion" in joined
    assert "did not reach an EOS" in joined
    print("[PASS] test_negation_and_contradiction_logic")


def test_real_model_outputs():
    import app
    from utils.processing import image_transform

    tfm = image_transform(512)
    for fn in ("examples/example1.png", "examples/example2.jpg"):
        pil = Image.open(fn).convert("RGB")
        pv = tfm(pil).unsqueeze(0).to(app.DEVICE)
        with torch.no_grad():
            gen_ids, _, attentions = app.model.generate(
                pixel_values=pv, max_new_tokens=60, output_attentions=True
            )
        ids = app._strip_trailing_special(gen_ids[0].tolist())
        words, word2tok = app._words_and_map_from_tokens_simple(ids)
        report_text = app.tokenizer.decode(ids, skip_special_tokens=True)
        preds = app.classifier_model.predict(pil)
        sorted_preds = sorted(preds.items(), key=lambda x: x[1], reverse=True)

        ctx = {
            "report_text": report_text,
            "word_count": len(words),
            "token_count": len(ids),
            "max_new_tokens": 60,
            "eos_reached": app.tokenizer.eos_token_id in gen_ids[0].tolist(),
            "classification_scores": sorted_preds,
        }

        rep = get_generated_report(ctx)
        cls = get_classification_scores(ctx)
        cmp_res = compare_report_and_classification(ctx)
        attn_res = get_attention_summary(0, attentions, words, word2tok, mean_layers=True, mean_heads=True)
        summary = build_structured_summary(ctx)

        assert rep["status"] == "ok" and len(rep["report_text"]) > 10
        assert cls["status"] == "ok" and len(cls["scores"]) == 6
        assert cmp_res["status"] == "ok"
        assert attn_res["status"] == "ok" and len(attn_res["quadrant_image_mass"]) == 4
        assert summary["status"] == "ok"

        print(f"[PASS] {fn}: top={cls['highest_label']} ({cls['highest_percentage']}), "
              f"words={rep['word_count']}, inconsistencies={cmp_res['inconsistency_count']}, "
              f"img_mass_word0={attn_res['image_attention_mass']}")


if __name__ == "__main__":
    test_missing_context_and_bounds()
    test_negation_and_contradiction_logic()
    test_real_model_outputs()
    print("ALL STAGE 1 TESTS PASSED")
