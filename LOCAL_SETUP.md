# Local Setup & Usage Guide — CXR-Findings-AI

> **Research & Educational Use Only:** This application is a research prototype (DINOv3 + modified GPT-2) and is **not** a certified medical device or clinical diagnostic tool. Always consult a qualified radiologist or physician for medical interpretation.

---

## 1. Prerequisites & Installation
- **OS / Python:** Windows 10/11 with **Python 3.12** (64-bit).
- **Checkpoints** (must be present in `C:\Users\Hp\Desktop\CXR-Findings-AI`):
  - `complete_model.safetensor` (generation + segmentation + projection + decoder weights)
  - `classification.pth` (DINOv3 ViT-S/16 + 6-class MLP classifier weights)

### Virtual Environment Setup (Already Completed in `.venv`)
```powershell
cd C:\Users\Hp\Desktop\CXR-Findings-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*Note on DINOv3 models:* Both checkpoints already contain the trained DINOv3 ViT-S/16 and DINOv3 ConvNeXt-Small weights. `utils/complete_model.py` and `app.py` automatically fall back to the matching local `transformers` configuration classes when gated Hugging Face repositories are inaccessible.

---

## 2. Starting the Application
```powershell
cd C:\Users\Hp\Desktop\CXR-Findings-AI
.\.venv\Scripts\Activate.ps1
python app.py
```
Open the local URL in your browser:
```
http://127.0.0.1:7860/
```

---

## 3. Radiology AI Companion Configuration

The companion uses an OpenAI-compatible `/chat/completions` client (`agent/companion.py` via `httpx`) with six session-scoped tools (`agent/tools.py`).

### OpenRouter / OpenAI-Compatible Setup (Optional)
Set environment variables in PowerShell **before** running `python app.py` (never commit keys):
```powershell
$env:CXR_AGENT_API_KEY = "sk-or-v1-..."
$env:CXR_AGENT_BASE_URL = "https://openrouter.ai/api/v1"   # or https://api.openai.com/v1
$env:CXR_AGENT_MODEL = "openai/gpt-4o-mini"
$env:CXR_AGENT_TIMEOUT = "30"
```

### Offline Tool-Only Mode (Default when `CXR_AGENT_API_KEY` is unset)
- If `CXR_AGENT_API_KEY` is not set, the companion automatically starts in **Offline Tool-Only Mode**.
- Conversational LLM phrasing is unavailable, and requests are routed deterministically to the six local Python tools without crashing or re-running model inference.

---

## 4. Agent Capabilities
- **Report explanation:** Retrieves the current session's generated report, word/token count, EOS status, and placeholder count.
- **Classification explanation:** Reports all six independent multi-label sigmoid scores (`0.0%`–`100.0%`).
- **Inconsistency detection:** Compares report clauses (with negation and uncertainty handling) against classifier scores to flag internal contradictions and cross-model divergences.
- **Medical terminology:** Provides plain-language definitions for common thoracic radiology terms.
- **Attention visualization explanation:** Summarizes factual `32×32` image-vs-text attention mass and quadrant distributions without claiming anatomical proof.
- **Structured summaries & session isolation:** Stores `state_analysis_context` and `state_chat_history` per browser session in `gr.State`.

---

## 5. Known Limitations
1. **Not clinically validated:** Research prototype only (`classification.pth` `best_val_auc ≈ 0.7581`).
2. **GPT-2 EOS & report artifacts:** The decoder was trained with `pad_token_id == eos_token_id` (`50256`) masked as `-100`, so it does not emit EOS and can produce `"___"` placeholders, `"CT from ___"` artifacts, and self-contradictions.
3. **Unverified `label_cols` provenance:** `classification.pth` omits `label_cols`; `app.py` uses the repository's hardcoded 6-class order.
4. **Attention normalization:** UI heatmaps are min-max normalized per word (`[0, 255]`) and do not prove anatomical pathology.
5. **CPU inference latency:** `torch 2.9.0+cpu` takes ~10–20s per image analysis; companion chat responses run in <1s in offline mode.
6. **Live OpenRouter verification:** Live external API verification remains pending until `CXR_AGENT_API_KEY` is provided by the user.

---

## Google Gemini API Connection (Verified)
- `python-dotenv` is installed in `.venv` (and listed in `requirements.txt`), and `load_dotenv(override=False)` runs automatically before `AgentConfig.from_env()` and `RadiologyCompanion()` in `app.py` and `agent/companion.py`.
- Root `.env` is ignored by Git via `.gitignore`.
- **Gemini Configuration in `.env`:**
  ```env
  CXR_AGENT_API_KEY=<your-gemini-api-key>
  CXR_AGENT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  CXR_AGENT_MODEL=gemini-3-flash-preview
  CXR_AGENT_TIMEOUT=60
  ```
- **Model Note:** Google's OpenAI-compatible endpoint currently returns `HTTP 404` for `gemini-2.5-flash` on newer API keys (*"no longer available to new users"*); `agent/companion.py` automatically falls back to `gemini-3-flash-preview` when `generativelanguage.googleapis.com` returns `404`, and preserves Gemini 3 `extra_content` (`thought_signature`) across tool-calling turns.
- **Verified Live Tests:** `tests/test_gemini_live.py`, `tests/test_agent_tools.py` (Stage 1), `tests/test_agent_companion.py` (Stage 2), `tests/test_stage3_live.py` (Stage 3), and `tests/test_stage4_e2e.py` (Stage 4) all passed against the live Gemini-connected server at `http://127.0.0.1:7860/`.
