"""
Session-scoped inspection and analysis tools for the Radiology AI Companion.

All tools operate strictly on per-session Gradio state objects passed as arguments
(never module-level global scan state) and strictly distinguish model-generated
outputs from established clinical facts.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_NEGATION_PATTERNS = (
    r"\bno\b",
    r"\bnot\b",
    r"\bwithout\b",
    r"\babsent\b",
    r"\bnegative\s+for\b",
    r"\bno\s+evidence\s+(?:of|for)\b",
    r"\bno\s+definite\b",
    r"\bresolved\b",
    r"\bclear\b",
)

_UNCERTAINTY_PATTERNS = (
    r"\bmay\s+be\b",
    r"\bcould\s+(?:reflect|represent)\b",
    r"\bpossible\b",
    r"\bpossibly\b",
    r"\blikely\b",
    r"\bcannot\s+exclude\b",
    r"\bsuspect(?:ed)?\b",
    r"\bquestionable\b",
    r"\bappear(?:s)?\s+to\b",
)

_DISEASE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Cardiomegaly": ("cardiomegaly", "enlarged heart", "cardiac enlargement", "cardiomediastinal", "cardiomediac"),
    "Consolidation": ("consolidation", "pneumonia", "airspace opacity", "opacification"),
    "Edema": ("edema", "pulmonary vascular congestion", "vascular congestion", "fluid overload"),
    "Atelectasis": ("atelectasis", "atelectatic", "volume loss"),
    "Pleural Effusion": ("pleural effusion", "effusion", "pleural fluid"),
    "No Findings": ("lungs are clear", "no acute", "within normal limits", "normal in size"),
}

_MEDICAL_GLOSSARY: Dict[str, Dict[str, str]] = {
    "cardiomegaly": {
        "term": "Cardiomegaly",
        "plain_language": "An enlarged heart silhouette on a chest X-ray, which can be associated with high blood pressure, heart failure, valve disease, or projection/positioning effects.",
    },
    "consolidation": {
        "term": "Consolidation",
        "plain_language": "A region of lung tissue filled with fluid, pus, blood, or cells instead of air—commonly seen with pneumonia or infection.",
    },
    "edema": {
        "term": "Pulmonary Edema",
        "plain_language": "Excess fluid in the lung airspaces or tissue, often related to heart strain or fluid overload.",
    },
    "pulmonary edema": {
        "term": "Pulmonary Edema",
        "plain_language": "Excess fluid in the lung airspaces or tissue, often related to heart strain or fluid overload.",
    },
    "atelectasis": {
        "term": "Atelectasis",
        "plain_language": "Partial collapse or incomplete inflation of a portion of the lung, frequently seen after shallow breathing, mucus plugging, or nearby compression.",
    },
    "pleural effusion": {
        "term": "Pleural Effusion",
        "plain_language": "Excess fluid collecting in the pleural space between the lung and the chest wall.",
    },
    "pneumothorax": {
        "term": "Pneumothorax",
        "plain_language": "Air in the pleural space between the lung and chest wall, which can cause part or all of the lung to collapse.",
    },
    "pneumonia": {
        "term": "Pneumonia",
        "plain_language": "An infection causing inflammation and fluid/pus buildup in the lung air sacs.",
    },
    "mediastinal": {
        "term": "Mediastinal",
        "plain_language": "Relating to the mediastinum—the central chest compartment between the lungs containing the heart, great vessels, trachea, and esophagus.",
    },
    "hilar": {
        "term": "Hilar (Hilum)",
        "plain_language": "Relating to the lung roots where blood vessels, airways (bronchi), and lymph nodes enter each lung.",
    },
    "picc": {
        "term": "PICC Line",
        "plain_language": "Peripherally Inserted Central Catheter—a thin, long intravenous tube inserted in an arm vein and guided toward a large vein near the heart.",
    },
    "svc": {
        "term": "SVC (Superior Vena Cava)",
        "plain_language": "The large vein that returns blood from the upper body directly into the right atrium of the heart.",
    },
    "opacity": {
        "term": "Opacity",
        "plain_language": "A whiter/denser area on an X-ray indicating tissue, fluid, or overlapping structures blocking more X-ray photons than air-filled lung.",
    },
}


def _classify_clause_polarity(clause: str, keyword: str) -> str:
    """Determine whether a keyword mention in a clause is negated, uncertain, or positive."""
    idx = clause.find(keyword)
    window_start = max(0, idx - 48)
    prefix = clause[window_start : idx + len(keyword)]
    for pat in _NEGATION_PATTERNS:
        if re.search(pat, prefix):
            return "negated"
    for pat in _UNCERTAINTY_PATTERNS:
        if re.search(pat, prefix):
            return "uncertain"
    return "positive"


# ---------------------------------------------------------------------------
# Public session-scoped tools
# ---------------------------------------------------------------------------

def get_generated_report(analysis_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the current scan's generated report text and generation metadata."""
    if not analysis_ctx or not isinstance(analysis_ctx, dict) or not analysis_ctx.get("report_text"):
        return {
            "status": "no_scan_analyzed",
            "message": "No chest X-ray has been analyzed in this session yet. Upload an image and click 'Analyze X-Ray & Classify' first.",
        }

    report_text = str(analysis_ctx.get("report_text", "")).strip()
    placeholders = re.findall(r"_{2,}", report_text)
    return {
        "status": "ok",
        "report_text": report_text,
        "word_count": int(analysis_ctx.get("word_count", len(report_text.split()))),
        "token_count": int(analysis_ctx.get("token_count", 0)),
        "max_new_tokens": int(analysis_ctx.get("max_new_tokens", 0)),
        "eos_reached": bool(analysis_ctx.get("eos_reached", False)),
        "placeholders_detected": len(placeholders),
        "source_note": "Generated by the local DINOv3 + modified GPT-2 model; not a clinician-verified radiology report.",
    }


def get_classification_scores(analysis_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the six disease classification labels, raw sigmoid scores (0-1), and formatted percentages."""
    if not analysis_ctx or not isinstance(analysis_ctx, dict) or not analysis_ctx.get("classification_scores"):
        return {
            "status": "no_scan_analyzed",
            "message": "No classification scores are available for this session yet.",
        }

    raw_scores: Sequence[Tuple[str, float]] = analysis_ctx["classification_scores"]
    formatted = []
    for item in raw_scores:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        label, prob = str(item[0]), float(item[1])
        formatted.append(
            {
                "label": label,
                "raw_sigmoid": round(prob, 4),
                "percentage": f"{prob * 100:.1f}%",
            }
        )

    if not formatted:
        return {
            "status": "no_scan_analyzed",
            "message": "Classification scores are empty or malformed.",
        }

    formatted.sort(key=lambda x: x["raw_sigmoid"], reverse=True)
    return {
        "status": "ok",
        "score_type": "independent_multilabel_sigmoid",
        "scores": formatted,
        "highest_label": formatted[0]["label"],
        "highest_percentage": formatted[0]["percentage"],
        "caveat": "Scores are independent multi-label sigmoids (0-100%, they do not sum to 100%) and are not a medical diagnosis.",
    }


def compare_report_and_classification(analysis_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare generated report statements (handling negation and uncertainty) against
    the 6 classification scores and flag internal or cross-model inconsistencies.
    """
    if not analysis_ctx or not isinstance(analysis_ctx, dict) or not analysis_ctx.get("report_text"):
        return {
            "status": "no_scan_analyzed",
            "message": "No analyzed scan context available to compare.",
        }

    report_text = str(analysis_ctx.get("report_text", "")).strip()
    scores_list = analysis_ctx.get("classification_scores") or []
    score_map = {str(lbl): float(val) for lbl, val in scores_list}

    clauses = [c.strip().lower() for c in re.split(r"[.;]", report_text) if c.strip()]
    mentions: Dict[str, List[str]] = {lbl: [] for lbl in _DISEASE_KEYWORDS}

    for clause in clauses:
        for label, kws in _DISEASE_KEYWORDS.items():
            for kw in kws:
                if kw in clause:
                    pol = _classify_clause_polarity(clause, kw)
                    mentions[label].append(pol)
                    break

    inconsistencies: List[str] = []

    # 1. Internal report contradiction: "lungs are clear" alongside positive/uncertain pathology
    has_clear_claim = "positive" in mentions["No Findings"] or any("lungs are clear" in c for c in clauses)
    pathology_labels = [l for l in _DISEASE_KEYWORDS if l != "No Findings"]
    pos_or_unc_pathologies = [
        l for l in pathology_labels if any(p in ("positive", "uncertain") for p in mentions[l])
    ]
    if has_clear_claim and pos_or_unc_pathologies:
        inconsistencies.append(
            f"Internal report contradiction: report states normal/clear findings while also mentioning "
            f"{', '.join(pos_or_unc_pathologies)}."
        )

    # 2. Classifier internal overlap: No Findings >= 0.50 alongside pathology >= 0.50
    nf_score = score_map.get("No Findings")
    high_pathologies = [l for l in pathology_labels if score_map.get(l, 0.0) >= 0.50]
    if nf_score is not None and nf_score >= 0.50 and high_pathologies:
        inconsistencies.append(
            f"Multi-label classifier overlap: 'No Findings' ({nf_score * 100:.1f}%) and "
            f"{', '.join(f'{l} ({score_map[l] * 100:.1f}%)' for l in high_pathologies)} are both >= 50%."
        )

    # 3. Cross-model divergence: report vs classifier
    for label in pathology_labels:
        sc = score_map.get(label)
        if sc is None:
            continue
        pols = mentions[label]
        if sc >= 0.50 and "negated" in pols and "positive" not in pols:
            inconsistencies.append(
                f"Cross-model divergence for {label}: classifier scores {sc * 100:.1f}% while the generated report negates it."
            )
        elif sc < 0.25 and "positive" in pols:
            inconsistencies.append(
                f"Cross-model divergence for {label}: generated report mentions {label} positively while classifier scores only {sc * 100:.1f}%."
            )

    if re.search(r"_{2,}", report_text) or "ct from" in report_text.lower():
        inconsistencies.append(
            "Report contains training-data artifacts (e.g., '___' de-identification placeholders or 'CT from' phrasing)."
        )

    if not bool(analysis_ctx.get("eos_reached", False)):
        inconsistencies.append(
            "Generated report did not reach an EOS token and may be truncated at max_new_tokens."
        )

    return {
        "status": "ok",
        "report_mentions": {k: v for k, v in mentions.items() if v},
        "inconsistencies": inconsistencies,
        "inconsistency_count": len(inconsistencies),
        "limitation_note": (
            "Flagging inconsistencies compares two separate model outputs (GPT-2 text vs. DINOv3 classifier) "
            "and does not establish which output, if either, is medically accurate."
        ),
    }


def get_attention_summary(
    selected_word_idx: Optional[int],
    attentions: Any,
    words_gen: Optional[Sequence[str]],
    word2tok: Optional[Sequence[int]],
    layer: int = 0,
    head: int = 0,
    mean_layers: bool = True,
    mean_heads: bool = True,
    img_token_len: int = 1024,
) -> Dict[str, Any]:
    """
    Compute factual spatial and cross-modal attention statistics for a selected word
    without copying large attention tensors or claiming anatomical causality.
    """
    if attentions is None or not words_gen or not word2tok:
        return {
            "status": "no_attention_available",
            "message": "No attention tensors are available for this session yet.",
        }

    if selected_word_idx is None:
        selected_word_idx = 0

    try:
        widx = int(selected_word_idx)
    except (TypeError, ValueError):
        return {"status": "invalid_index", "message": "selected_word_idx must be an integer."}

    if not (0 <= widx < len(words_gen)) or not (0 <= widx < len(word2tok)):
        return {
            "status": "invalid_index",
            "message": f"selected_word_idx {widx} is out of range (0..{min(len(words_gen), len(word2tok)) - 1}).",
        }

    step_idx = int(word2tok[widx])
    if not (0 <= step_idx < len(attentions)):
        return {
            "status": "invalid_index",
            "message": f"Token step index {step_idx} is out of range (0..{len(attentions) - 1}).",
        }

    step_attn = attentions[step_idx]
    num_layers = len(step_attn)
    if num_layers == 0:
        return {"status": "invalid_tensor", "message": "Selected step has no layer attention tensors."}

    if not mean_layers and not (0 <= int(layer) < num_layers):
        return {
            "status": "invalid_index",
            "message": f"Layer {layer} is out of range (0..{num_layers - 1}).",
        }

    with torch.no_grad():
        if mean_layers:
            # Average only the last query row across layers without cloning full prefix matrices
            layer_rows = [t[0, :, -1, :] for t in step_attn]
            attn_heads_keys = torch.stack(layer_rows, dim=0).mean(dim=0)  # [H, K]
        else:
            t = step_attn[int(layer)]
            if t.ndim != 4 or t.shape[0] < 1:
                return {"status": "invalid_tensor", "message": f"Unexpected attention tensor shape: {tuple(t.shape)}."}
            attn_heads_keys = t[0, :, -1, :]  # [H, K]

        num_heads = int(attn_heads_keys.shape[0])
        if not mean_heads and not (0 <= int(head) < num_heads):
            return {
                "status": "invalid_index",
                "message": f"Head {head} is out of range (0..{num_heads - 1}).",
            }

        attn_1d = attn_heads_keys.mean(dim=0) if mean_heads else attn_heads_keys[int(head)]
        attn_1d = attn_1d.detach().float().cpu()

    k_len = int(attn_1d.shape[0])
    img_len = min(int(img_token_len), k_len)
    img_part = attn_1d[:img_len]
    text_part = attn_1d[img_len:]

    img_mass = float(img_part.sum().item())
    text_mass = float(text_part.sum().item()) if text_part.numel() > 0 else 0.0

    quadrants = {}
    peak_rc = None
    if img_len == 1024:
        grid = img_part.view(32, 32)
        quadrants = {
            "upper_left_image": round(float(grid[:16, :16].sum().item()), 4),
            "upper_right_image": round(float(grid[:16, 16:].sum().item()), 4),
            "lower_left_image": round(float(grid[16:, :16].sum().item()), 4),
            "lower_right_image": round(float(grid[16:, 16:].sum().item()), 4),
        }
        flat_idx = int(torch.argmax(img_part).item())
        peak_rc = [flat_idx // 32, flat_idx % 32]

    return {
        "status": "ok",
        "selected_word": str(words_gen[widx]),
        "word_index": widx,
        "token_step": step_idx,
        "layer_mode": "mean" if mean_layers else int(layer),
        "head_mode": "mean" if mean_heads else int(head),
        "total_keys": k_len,
        "image_attention_mass": round(img_mass, 4),
        "prior_text_attention_mass": round(text_mass, 4),
        "image_patch_min": round(float(img_part.min().item()), 6),
        "image_patch_max": round(float(img_part.max().item()), 6),
        "peak_patch_row_col": peak_rc,
        "quadrant_image_mass": quadrants,
        "interpretation_caveat": (
            "Attention weights show where the decoder distributed softmax weight over the 32x32 image patches "
            "and prior text tokens (the UI applies per-word min-max normalization). High attention does not "
            "constitute proof of an anatomical abnormality."
        ),
    }


def explain_medical_term(term: str) -> Dict[str, Any]:
    """Return a plain-language definition for common thoracic radiology terms."""
    cleaned = (term or "").strip().lower()
    if not cleaned:
        return {"status": "invalid_input", "message": "Please provide a medical term to explain."}

    if cleaned in _MEDICAL_GLOSSARY:
        entry = _MEDICAL_GLOSSARY[cleaned]
        return {
            "status": "ok",
            "found": True,
            "term": entry["term"],
            "plain_language_explanation": entry["plain_language"],
            "note": "General educational definition only; not medical advice.",
        }

    # Substring fallback for multi-word queries
    for key, entry in _MEDICAL_GLOSSARY.items():
        if key in cleaned or cleaned in key:
            return {
                "status": "ok",
                "found": True,
                "term": entry["term"],
                "plain_language_explanation": entry["plain_language"],
                "note": "General educational definition only; not medical advice.",
            }

    return {
        "status": "ok",
        "found": False,
        "term": term.strip(),
        "plain_language_explanation": None,
        "note": "Term not in the local thoracic glossary; if using an LLM, explain only using established medical knowledge without fabricating scan findings.",
    }


def build_structured_summary(analysis_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a strictly grounded structured summary from available session model outputs."""
    report_info = get_generated_report(analysis_ctx)
    if report_info.get("status") != "ok":
        return report_info

    class_info = get_classification_scores(analysis_ctx)
    cmp_info = compare_report_and_classification(analysis_ctx)

    return {
        "status": "ok",
        "generated_report": report_info["report_text"],
        "generation_metadata": {
            "word_count": report_info["word_count"],
            "token_count": report_info["token_count"],
            "eos_reached": report_info["eos_reached"],
            "placeholders_detected": report_info["placeholders_detected"],
        },
        "classification": class_info.get("scores", []),
        "consistency_flags": cmp_info.get("inconsistencies", []),
        "disclaimer": (
            "All outputs above are generated by research AI models (DINOv3 + modified GPT-2) and are not "
            "a medical diagnosis. Always consult a qualified radiologist or physician."
        ),
    }
