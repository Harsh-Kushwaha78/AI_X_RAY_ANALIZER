# CXR-Findings-AI — Interactive Chest X-Ray Analysis & Radiology AI Companion

> **Medical Disclaimer:** **CXR-Findings-AI is a research and educational prototype only.** It is **not** a clinically validated diagnostic system, medical device, or substitute for professional medical judgment. Outputs may contain inaccuracies, omissions, or contradictions. Always consult a qualified radiologist or physician for clinical interpretation and medical decisions.

---

## 1. Overview
**CXR-Findings-AI** is an interactive multimodal chest X-ray (CXR) analysis workstation built with **Gradio**, **PyTorch**, and **Hugging Face Transformers**, featuring:
- **Radiology Findings Generation** from chest X-ray images using a DINOv3 vision encoder and a modified GPT-2 decoder.
- **Six-Category Thoracic Disease Classification** using independent multi-label sigmoid probabilities.
- **Cross-Modal Attention Visualization** (Original, Attention Overlay, Pure Heatmap, and word-level token inspection across layers and heads).
- **Radiology AI Companion** powered by an OpenAI-compatible LLM tool-calling engine (tested with Google Gemini) and a deterministic **Offline Tool-Only Mode** fallback.
- **3D Anatomical WebGL Experience** using Three.js (persistent full-page floating skeletal structures + Hero 3D thoracic lungs hologram).

---

## 2. Problem Statement
Interpreting automated chest X-ray models in research and educational settings is often opaque:
1. Vision–language decoders can produce plausible-sounding text that contradicts classifier predictions or contains training artifacts.
2. Users need to inspect *which* image regions and prior tokens a decoder attended to for each generated word.
3. Multi-label sigmoid outputs are frequently misunderstood if not clearly separated from softmax probabilities or clinical diagnoses.

---

## 3. Project Objectives
- Provide a unified, local-first workstation for **findings generation**, **multi-label classification**, and **token-level attention interpretability**.
- Surface **automated consistency checks** between generated text and classifier scores without modifying or fabricating predictions.
- Integrate a **session-isolated Radiology AI Companion** that grounds every answer in actual session outputs and explicitly distinguishes AI outputs from clinical facts.

---

## 4. Main Features
- **3D Anatomical UI:** Midnight-navy / electric-blue / icy-cyan / violet glassmorphism interface with a persistent Three.js skeletal background and Hero 3D thoracic lungs hologram.
- **Radiograph Input:** Drag-and-drop image upload or one-click random sample loader (`examples/`).
- **Findings Generation:** Autoregressive radiology report generation (`max_new_tokens` configurable from 5 to 200).
- **6-Class Disease Scoring:** Independent sigmoid probability bars + collapsible tabular breakdown.
- **Attention Explorer:** Synchronized **Original**, **Attention Overlay**, and **Attention Heatmap** (`32×32` patch grid) with layer, head, mean-pooling, and per-word controls.
- **Radiology AI Companion:** Conversational assistant with 6 session-scoped tools, quick-action chips, duplicate-submit protection, and automatic fallback to **Offline Tool-Only Mode**.

---

## 5. System Architecture & Workflow
```text
[Chest X-Ray Image]
   ├──► DINOv3 ViT-S/16 (512×512 → 1024 patches) ─► LinearProjection (384→768) ──┐
   ├──► DinoUNet (DINOv3 ConvNeXt-Small) ─────────► Layer-wise Segmentation Mask ─┼─► Modified GPT-2 Decoder ─► Report + Attentions
   └──► DINOv3 ViT-S/16 (224×224, mean pool) ─────► EmbeddingClassifier MLP ─────► 6 Sigmoid Scores
                                                                                       │
[Session gr.State: analysis_ctx + attentions] ◄────────────────────────────────────────┘
   └──► Radiology AI Companion (agent/companion.py + agent/tools.py)
           ├── Online: OpenAI-compatible / Gemini tool-calling
           └── Offline: Deterministic Tool-Only Mode
```

---

## 6. Technologies & Libraries Used
- **UI & 3D:** `gradio==5.49.1`, Three.js (`r160`), custom CSS/HTML/JS (`ui/styles.py`, `ui/components.py`)
- **Deep Learning:** `torch==2.9.0`, `torchvision==0.24.0`, `transformers==4.57.1`, `safetensors==0.6.2`
- **Image & Visualization:** `Pillow==11.3.0`, `matplotlib==3.10.7`, `numpy==2.2.6`
- **Companion & Config:** `httpx`, `python-dotenv`, `fsspec==2025.10.0`

---

## 7. DINOv3 Vision Encoder & Modified GPT-2 Decoder
- **Vision Encoder (`utils/complete_model.py`):** `DINOv3ViTModel` (`hidden_size=384`, `12` layers, `6` heads, `patch_size=16`, `4` register tokens). At `512×512`, `tokens[:, 5:, :]` yields `1024` (`32×32`) patch tokens projected to `768` dimensions.
- **Segmentation Mask (`DinoUNet`):** `DINOv3ConvNextModel` (`depths=[3, 3, 27, 3]`, `hidden_sizes=[96, 192, 384, 768]`) + U-Net decoder generating layer-wise spatial masks for `GPT2ModelModified`.
- **Report Decoder (`utils/modifiedGPT2.py`):** `GPT2LMHeadModelModified` with positional embeddings expanded to `2048` positions (`1024` image prefix + up to `1024` text tokens) and cached causal-mask alignment.
- *Local Fallback:* Both `utils/complete_model.py` and `app.py` fall back to local `transformers` DINOv3 config classes when gated Hugging Face DINOv3 repositories are unavailable, loading all trained weights from the local checkpoints.

---

## 8. Six-Category Classification System
`ChestXrayPredictor` (`app.py`) predicts scores for six thoracic labels:
1. `Cardiomegaly`
2. `Consolidation`
3. `Edema`
4. `Atelectasis`
5. `Pleural Effusion`
6. `No Findings`

*(Note: `classification.pth` does not embed a `label_cols` list, so `app.py` uses the repository's default 6-class order.)*

---

## 9. Sigmoid & Multi-Label Classification
- The classifier applies **element-wise `torch.sigmoid(logits)`** rather than softmax.
- Each label is scored independently in `[0.0, 1.0]` (`0.0%`–`100.0%`); probabilities **do not sum to 100%**, and multiple labels (including `No Findings` and a pathology) can score high simultaneously.

---

## 10. Consistency-Checking Mechanism
`compare_report_and_classification()` in `agent/tools.py`:
- Splits the generated report into clauses and evaluates **negation** (`no`, `without`, `negative for`, `clear`) and **uncertainty** (`may be`, `could reflect`, `cannot exclude`) patterns.
- Flags:
  - Internal report contradictions (e.g., *"lungs are clear"* alongside positive pathology mentions).
  - Multi-label classifier overlaps (`No Findings >= 50%` alongside a pathology `>= 50%`).
  - Cross-model divergences (report negates a high-scoring label or affirms a low-scoring label).
  - Training artifacts (`___` de-identification placeholders, `CT from` references) and non-EOS truncation.

---

## 11. Attention Heatmap & Overlay Visualization
- During `model.generate(..., output_attentions=True)`, `app.py` extracts decoder attention weights for the selected generated word, layer, and head (or mean across layers/heads).
- The `1024` image-prefix weights are reshaped to `32×32`, **min-max normalized per word** to `[0, 255]`, colorized with Matplotlib's `magma` colormap, and blended onto the original radiograph (`alpha=0.35`).
- **Caveat:** Min-max normalization stretches even diffuse weights to full contrast; attention maps reflect token weighting, **not** proof of anatomical abnormality.

---

## 12. Radiology AI Companion & Gemini Integration
- Implemented in `agent/companion.py` using an OpenAI-compatible `/chat/completions` client (`httpx`).
- Configured via `.env` (supports Google Gemini's OpenAI-compatible endpoint, OpenRouter, or other compatible providers).
- Optimized for low-RPM tiers by pre-injecting a compact `[CURRENT_SCAN_CONTEXT]` snapshot into the system prompt (1 API call for most questions) and caching resolved model fallbacks.
- Strictly session-isolated via Gradio `gr.State` (`state_analysis_context`, `state_chat_history`).

---

## 13. Python Tools & Offline Fallback
Six session-scoped tools in `agent/tools.py`:
1. `get_generated_report(analysis_ctx)`
2. `get_classification_scores(analysis_ctx)`
3. `compare_report_and_classification(analysis_ctx)`
4. `get_attention_summary(selected_word_idx, attentions, words_gen, word2tok, ...)`
5. `explain_medical_term(term)`
6. `build_structured_summary(analysis_ctx)`

If `CXR_AGENT_API_KEY` is unset or an API error / `HTTP 429` occurs, the companion switches immediately to **Offline Tool-Only Mode** (`"Offline Mode – Local AI Tools Active"`), answering deterministically via the local Python tools without exposing keys or internal error details.

---

## 14. Installation & Model Checkpoints

### A. Clone & Create Virtual Environment (Python 3.12)
```powershell
git clone https://github.com/<your-username>/AI_X_RAY_ANALIZER.git
cd AI_X_RAY_ANALIZER
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### B. Obtain Model Checkpoints (Excluded from GitHub)
Model weight files exceed GitHub's 100 MB limit / storage policy and are excluded from this repository. Download the trained checkpoints from the original Hugging Face Space (`https://huggingface.co/spaces/manu02/CXR-Findings-AI`) and place them in the project root:
- `complete_model.safetensor` (~793 MB)
- `classification.pth` (~91 MB)

---

## 15. Environment Variable Configuration
Copy `.env.example` to `.env` (never commit `.env`):
```env
CXR_AGENT_API_KEY=your_api_key_here
CXR_AGENT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
CXR_AGENT_MODEL=gemini-3-flash-preview
CXR_AGENT_TIMEOUT=60
```
Leave `CXR_AGENT_API_KEY` blank to run in **Offline Tool-Only Mode**.

---

## 16. How to Run
```powershell
cd C:\Users\Hp\Desktop\CXR-Findings-AI
.\.venv\Scripts\Activate.ps1
python app.py
```
Open **`http://127.0.0.1:7860/`** in your browser.

---

## 17. Screenshots
- `[Placeholder: Hero Section — 3D Thoracic Lungs & Floating Skeletal Background]`
- `[Placeholder: Chest X-Ray Analysis Workspace — Report, Sigmoid Bars & Attention Maps]`
- `[Placeholder: Radiology AI Companion — Consistency Check & Offline Mode]`

*(Original reference screenshot: `assets/app_view.png`)*

---

## 18. Limitations & Future Improvements
- **Non-EOS decoder termination:** The trained GPT-2 checkpoint masks `pad_token_id == eos_token_id` (`50256`) with `-100`, so generation stops at `max_new_tokens` rather than emitting EOS.
- **Report artifacts & contradictions:** Generated reports can include MIMIC-CXR `"___"` placeholders, `"CT from"` phrasing, and contradictory clauses when `repetition_penalty=1.2` is active.
- **CPU latency:** CPU inference (`torch+cpu`) takes ~10–20s per image.
- **Future improvements:** Fine-tuning with distinct `pad_token_id` vs `eos_token_id`, storing `label_cols` inside `classification.pth`, and GPU acceleration.

---

## 19. Medical Disclaimer
This software is provided strictly for **research, interpretability, and educational purposes**. It is **not** approved for clinical use, diagnosis, or treatment planning. Always seek the advice of a qualified radiologist or healthcare provider.
