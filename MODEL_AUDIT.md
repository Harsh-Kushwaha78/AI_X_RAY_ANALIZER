# CXR-Findings-AI Model & Pipeline Audit (`MODEL_AUDIT.md`)

**Status:** Verified fixes applied to `app.py` (backups saved as `app.py.bak` and `MODEL_AUDIT.md.bak`). Trained checkpoints (`complete_model.safetensor`, `classification.pth`) and model architecture remain unmodified.

---

## 1. Fixes Applied

### 1.1 Classification Percentage Bug (`app.py`)
- **Issue:** `ChestXrayPredictor.predict()` returns independent multi-label `torch.sigmoid(logits)` probabilities in `[0.0, 1.0]`, but `_run_all_logic()` formatted them as `f"{v:.1f}%"` without multiplying by `100` (100× underreporting).
- **Fix:** Updated `_run_all_logic()` ([app.py](app.py#L462)) to:
  ```python
  classification_data = [[k, f"{v * 100:.1f}%"] for k, v in sorted_preds]
  ```
- **Verification:** Softmax was **not** applied; independent multi-label sigmoid scores are preserved and now match `raw_sigmoid * 100` across all 5 test images.

### 1.2 GPT-2 Tokenizer & Vocabulary Compatibility (`app.py`)
- **Issue:** `utils/complete_model.py` already initializes `GPT2Tokenizer.from_pretrained("gpt2")` with `pad_token = eos_token` (`50256`, vocab size `50257`), matching `complete_model.safetensor` (`wte.weight` and `lm_head.weight` both `(50257, 768)`). Previously, `app.py` detected `pad_id == eos_id`, added `<|pad|>` (vocab size `50258`), and called `resize_token_embeddings(50258)` after loading the trained checkpoint.
- **Fix:** Removed the unnecessary `add_special_tokens({"pad_token": "<|pad|>"})` and `resize_token_embeddings` block in [app.py](app.py#L176-L183).
- **Verification:** Confirmed `len(tokenizer) == 50257`, `wte.weight` shape `(50257, 768)`, and `lm_head.weight` shape `(50257, 768)`.

---

## 2. Disease Label Mapping Verification

- `classification.pth` (`epoch=4`, `phase=bce_pretrain`, `best_val_auc=0.7581`) **does not contain `label_cols`**.
- Both [app.py](app.py#L104-L107) and [utils/complete_model.py](utils/complete_model.py#L431-L434) use the identical hardcoded fallback list:
  `["Cardiomegaly", "Consolidation", "Edema", "Atelectasis", "Pleural Effusion", "No Findings"]`
- **Uncertainty:** The repository contains no training script or dataset configuration file (`git log` only tracks Space dependency updates). While `example2.jpg` (a clear radiograph) scores `0.9568` (`95.7%`) on index 5 (`No Findings`), the exact training-time index-to-label mapping cannot be independently proven from the repository or `classification.pth` alone.

---

## 3. Text Generation Investigation

Tested generation settings on `example1.png` and `example2.jpg` (`max_new_tokens=100`, greedy decoding):
- **Default (`repetition_penalty=1.2`, `do_sample=False`):**
  - Never emits `eos_token_id` (`50256`) within 60 or 100 tokens (`eos=False`); output truncates at `max_new_tokens`.
  - Penalizing repeated normal-CXR phrases (`"is normal"`, `"no"`, `"pleural effusion"`) pushes the decoder into generating abnormal pathologies after a normal opening sentence (e.g., *"The lungs are clear... mild pulmonary edema with atelectasis... underlying pneumonia"*) and malformed terms/MIMIC-CXR artifacts (`"Porticuloperitoneum"`, `"Porticulator tube"`, `"CT from ___"`).
- **`repetition_penalty=1.0` (`do_sample=False`):**
  - Produces coherent normal sentences without contradictions or hallucinated pathology, **but enters an infinite repetition loop** (e.g., repeating `"The pulmonary vasculature is normal."` / `"No acute osseous abnormalities."`) and still does not emit EOS.
- **`repetition_penalty=1.2` + `no_repeat_ngram_size=3`:**
  - Produces identical output to `repetition_penalty=1.2` alone and still does not emit EOS.
- **Conclusion:** These are limitations of the trained `complete_model.safetensor` weights and greedy decoding; no decoding parameter change was applied to `utils/complete_model.py` because none resolves both looping and EOS termination without altering original model behavior.

---

## 4. Verified Test Results on Live Gradio App (`http://127.0.0.1:7860/`, `max_new_tokens=60`)

| Example | Raw Sigmoids | Verified UI Percentages | EOS Reached? | Attention Visuals | Generated Findings |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `example1.png` | Cardiom. `0.6991`, No Find. `0.6988`, Atel. `0.3541`, Consol. `0.3411`, Pleur. Eff. `0.1828`, Edema `0.1114` | Cardiom. `69.9%`, No Find. `69.9%`, Atel. `35.4%`, Consol. `34.1%`, Pleur. Eff. `18.3%`, Edema `11.1%` | No (`60` tok, `49` words) | Original, Overlay, Heatmap, HTML | *"The lungs are clear . There is no pleural effusion or pneumothorax seen on the lateral view , and there may be mild pulmonary edema with atelectasis in both lung bases which could reflect a combination of underlying pneumonia as well likely mediastinal congestion but not identified by radiograph"* |
| `example2.jpg` | No Find. `0.9568`, Consol. `0.1231`, Atel. `0.0782`, Pleur. Eff. `0.0668`, Cardiom. `0.0435`, Edema `0.0163` | No Find. `95.7%`, Consol. `12.3%`, Atel. `7.8%`, Pleur. Eff. `6.7%`, Cardiom. `4.4%`, Edema `1.6%` | No (`60` tok, `43` words) | Original, Overlay, Heatmap, HTML | *"The lungs are clear . The cardiomediac silhouette is normal in size with a left - sided Porticuloperitoneum and right ventricle within the lower SVC , unchanged from prior radiograph of \_\_\_ at \_\_\_ . No pleural effusion or pneumothorax identified on this"* |
| `example3.png` | Cardiom. `0.6817`, No Find. `0.6344`, Atel. `0.4426`, Consol. `0.3745`, Pleur. Eff. `0.2237`, Edema `0.1838` | Cardiom. `68.2%`, No Find. `63.4%`, Atel. `44.3%`, Consol. `37.5%`, Pleur. Eff. `22.4%`, Edema `18.4%` | No (`60` tok, `49` words) | Original, Overlay, Heatmap, HTML | *"The cardiac , mediastinal and hilar contours are normal . There is no focal consolidation or pneumothorax identified on the CT from \_\_\_ . The left lung appears clear without evidence of acute pneumonia in this patient with mild pulmonary edema noted atelectasis as well a right pleural effusion"* |
| `example4.png` | Consol. `0.5982`, Atel. `0.5911`, Cardiom. `0.5310`, Pleur. Eff. `0.5011`, No Find. `0.3964`, Edema `0.3963` | Consol. `59.8%`, Atel. `59.1%`, Cardiom. `53.1%`, Pleur. Eff. `50.1%`, No Find. `39.6%`, Edema `39.6%` | No (`60` tok, `48` words) | Original, Overlay, Heatmap, HTML | *"The lungs are clear . There is no focal consolidation , pleural effusion or pneumothorax identified on the CT from \_\_\_ . The cardiac silhouette appears normal in size with a left - sided Porticulator tube projecting over right mid lung apex and tip of thoracolumbar spine at"* |
| `example5.png` | Edema `0.7522`, Cardiom. `0.7106`, No Find. `0.4404`, Consol. `0.3633`, Atel. `0.2720`, Pleur. Eff. `0.1494` | Edema `75.2%`, Cardiom. `71.1%`, No Find. `44.0%`, Consol. `36.3%`, Atel. `27.2%`, Pleur. Eff. `14.9%` | No (`60` tok, `52` words) | Original, Overlay, Heatmap, HTML | *"The lungs are clear . There is no pleural effusion or pneumothorax identified on the lateral view , and there has been interval removal of a right - sided PICC line with tip in mid SVC region at lower lung volumes without evidence for pneumonia present but may be due to low"* |

---

## 5. Unresolved Limitations

1. **Report generation quality:** Self-contradictory findings, non-EOS truncation, `"___"` de-identification placeholders, and hallucinated medical terms (`"Porticuloperitoneum"`, `"Porticulator tube"`, `"CT from ___"`) are inherent to the trained `complete_model.safetensor` checkpoint.
2. **Unverified `label_cols` provenance:** `classification.pth` omits `label_cols` and no training script exists in the repository; the 6-class order relies on the consistent fallback list in `app.py` and `utils/complete_model.py`.
3. **Simultaneous `No Findings` and pathology scores:** Independent sigmoids allow both `No Findings` and pathology classes to score high simultaneously (e.g., `example1.png`: `Cardiomegaly 69.9%` and `No Findings 69.9%`).
4. **CPU-only execution:** `torch 2.9.0+cpu` runs reliably but slowly (~10–20s per image).

---

## 6. Deep-Dive Generation Pipeline & EOS Root-Cause Investigation

### 6.1 Image Embeddings, Prefix Length, Position IDs & Decoder Weights
- **Image prefix (`inputs_embeds`):**
  - `DINOEncoder` encodes `[1, 3, 512, 512]` into `[1, 1029, 384]` (1 CLS + 4 register + 1024 patches) and slices `tokens[:, 5:, :]` -> `[1, 1024, 384]`.
  - `LinearProjection` projects to `[1, 1024, 768]`, passed directly as `inputs_embeds` to `GPT2LMHeadModelModified.generate()`.
- **Position IDs (`wpe`):**
  - `create_decoder()` expands GPT-2's `wpe` from `1024` to `2048` positions (`(2048, 768)`), and `complete_model.safetensor` overwrites `decoder.transformer.wpe.weight` (`torch.equal == True`).
  - `cache_position` / `position_ids` are `0..1023` for the image prefix and `1024..1024+T-1` for generated tokens.
- **Checkpoint weight verification:**
  - `decoder.transformer.wte.weight is decoder.lm_head.weight` (`True`, tied `(50257, 768)`), and `wte`, `lm_head`, and `wpe` all match `complete_model.safetensor` bit-for-bit (`torch.equal == True`).

### 6.2 `modifiedGPT2.py` Attention, `past_key_values` & `segmentation_mask`
- **KV cache & `use_cache=True`:**
  - `past_key_values` uses `DynamicCache` and reaches `seq_len = 1083` (`1024` prefix + `59` prior text tokens) at step 59.
  - Controlled comparison on `example1.png` (`max_new_tokens=20`) confirmed `use_cache=True` and `use_cache=False` produce identical token IDs (`torch.equal == True`).
- **Two implementation bugs identified in `utils/modifiedGPT2.py` (not modified to preserve original behavior):**
  1. `GPT2ModelModified.forward()` ([utils/modifiedGPT2.py](utils/modifiedGPT2.py#L421-L429)) crops `causal_mask_modified` to `[:seq_len, :seq_len]` where `seq_len = input_shape[-1]`. During `use_cache=True` decoding (`seq_len == 1`), `causal_mask_modified` is cropped from `(1, 1, 1, 1024+t)` down to `(1, 1, 1, 1)` and broadcasts `segmentation_mask[:, i, 0, 0]` uniformly across all keys (canceling out in softmax).
  2. `GPT2AttentionModified.forward()` ([utils/modifiedGPT2.py](utils/modifiedGPT2.py#L113-L115)) sets `temp = self; temp.is_cross_attention = True` whenever `prefix_allowed_length is not None`, mutating `self.is_cross_attention` on self-attention modules.

### 6.3 Root Cause of Missing EOS Termination
- **EOS is NOT suppressed by `generate()` or `modifiedGPT2`.**
- Controlled `output_scores=True` checks across all 5 examples (`max_new_tokens=60`) show `eos_token_id=50256` receives near-zero probability at every step:
  - `example1.png`: `eos_max_prob = 0.000008`, `eos_best_rank = 730`
  - `example2.jpg`: `eos_max_prob = 0.000009`, `eos_best_rank = 512`
  - `example3.png`: `eos_max_prob = 0.000067`, `eos_best_rank = 436`
  - `example4.png`: `eos_max_prob = 0.000024`, `eos_best_rank = 451`
  - `example5.png`: `eos_max_prob = 0.000003`, `eos_best_rank = 693`
- **Root cause in training code ([utils/complete_model.py](utils/complete_model.py#L126-L162)):**
  - `CustomModel.__init__` sets `self.tokenizer.pad_token = self.tokenizer.eos_token` (`self.pad_token_id = 50256`).
  - `CustomModel.forward()` then masks padding tokens in training labels with:
    ```python
    text_labels[text_labels == self.pad_token_id] = -100
    ```
  - Because `pad_token_id == eos_token_id == 50256`, **every `eos_token_id` in the training targets was replaced with `-100` (ignored in cross-entropy loss)**. The model was never trained to predict `eos_token_id`.
- **Root cause of contradictions & malformed terms:**
  - With `repetition_penalty=1.0`, greedy decoding loops infinitely on normal phrases without emitting EOS.
  - With `repetition_penalty=1.2` (repo default), penalizing repeated normal phrases forces the decoder into contradictory abnormal pathologies and rare/malformed tokens (`"Porticuloperitoneum"`, `"CT from ___"`).

---

## 7. Attention & Mask Fixes (`utils/modifiedGPT2.py`) and Stopping Analysis

**Backups created before editing:** `utils/modifiedGPT2.py.bak`, `utils/complete_model.py.bak`.

### 7.1 Pre-Fix Bug Verification (`example1.png`, 60 tokens)
- **`is_cross_attention` mutation:** Confirmed `dec.transformer.h[0].attn.is_cross_attention` changed from `False` before `generate()` to `True` after `generate()`.
- **Causal-mask cropping:** During `use_cache=True` (`seq_len == 1`), `causal_mask_modified` was cropped to `(1, 1, 1, 1)`, broadcasting `segmentation_mask[:, i, 0, 0]` uniformly across all keys (canceling out in softmax) instead of applying the `32×32` (`1024`-token) segmentation mask to the image prefix keys.

### 7.2 Fixes Applied in `utils/modifiedGPT2.py`
1. **Removed `is_cross_attention` mutation** ([utils/modifiedGPT2.py](utils/modifiedGPT2.py#L113-L122)): Passed `self` directly to `attention_interface(...)` without mutating `self.is_cross_attention = True`.
2. **Fixed `causal_mask_modified` key-dimension retention** ([utils/modifiedGPT2.py](utils/modifiedGPT2.py#L407-L422)): Retained the full `(B, 1, q_len, k_len)` mask shape during `use_cache=True` decoding and sliced `segmentation_mask[:, i, q_start:q_end, :n_len]` using `cache_position` so all `1024` image-prefix keys receive their proper layer-wise segmentation mask at every decoding step.

### 7.3 Post-Fix Verification (`example1.png`, 60 tokens)
- `block 0 attn.is_cross_attention` after `generate()`: **`False`** (unmodified).
- Cached vs. uncached parity (`use_cache=True` vs `use_cache=False` over 60 steps):
  - Token sequence equality: **`True`** (`60/60` identical)
  - Max absolute logit difference across all 60 steps: **`0.000000e+00`**
- Segmentation-mask impact (`segmentation_mask=seg` vs `segmentation_mask=None`):
  - Max logit difference: **`6.921330e+01`**
  - With the fixed segmentation mask, `example1.png` no longer produces `"Porticuloperitoneum"`, whereas `segmentation_mask=None` still produces `"Porticuloperitoneum"`.

### 7.4 Safe Inference-Side Stopping Comparison (`max_new_tokens=100`, Fixed `modifiedGPT2.py`)
Because the model was never trained to predict `eos_token_id` (`50256`), `eos=False` at 100 tokens across all 5 examples. Trimming trailing incomplete fragments at the last complete sentence boundary (`.`) avoids mid-sentence cutoffs without fabricating findings:

| Example | Fixed-Mask 100-Token Raw Output | Trimmed to Last Complete Sentence (`.`) |
| :--- | :--- | :--- |
| `example1.png` | *"The lungs are clear. The cardiomediac silhouette is normal in size with mild pulmonary vascular congestion and pleural effusion unchanged, no pneumothorax or focal consolidation concerning for pneumonia identified on the lateral view from \_\_\_. No acute osseous abnormalities detected within this study of \_\_\_ cm above aorta as well bibasilar atelectasis noted but there may be small bilateral interstitial edema which could reflect underlying chronic bronchovascular disease without evidence to suggest infection by aspiration"* | *"The lungs are clear. The cardiomediac silhouette is normal in size with mild pulmonary vascular congestion and pleural effusion unchanged, no pneumothorax or focal consolidation concerning for pneumonia identified on the lateral view from \_\_\_."* |
| `example2.jpg` | *"The lungs are clear. The cardiomediac silhouette is normal in size with a left pleural effusion and no pneumothorax seen on the lateral view, but there may be mild pulmonary edema or atelectasis within this region of chronicity which could reflect underlying vascular congestion as well likely mediastinal fluid overload that cannot exclude pneumonia from examination without prior history for evidence concerning CHF infection/MVC abnormalities identified along both thoracic spine structures; however it appears to have been"* | *"The lungs are clear."* (aligns with `No Findings 95.7%`) |
| `example3.png` | *"The right PICC line is in place. The left pleural effusion and the pneumothorax are unchanged, with no focal consolidation or evidence of pulmonary edema concerning for pneumonia at this date has been identified on prior CT from \_\_\_. There may be a small bilateral opacification within both lungs which could represent mild interstitial markings but there appears to have increased opacity along some areas that likely reflect underlying bronchovascular crowding as well an endotracheal tube tip cannot exclude"* | *"The right PICC line is in place. The left pleural effusion and the pneumothorax are unchanged, with no focal consolidation or evidence of pulmonary edema concerning for pneumonia at this date has been identified on prior CT from \_\_\_."* |
| `example4.png` | *"The lungs are clear. The cardiomedic knob is mildly enlarged, with a small left pleural effusion and mild pulmonary edema unchanged since \_\_\_. There has been interval removal of the right hemidovascular endotracheal tube which may be present in appropriate clinical setting but could represent atelectasis or aspiration pneumonia as well likely mediastinal congestion without evidence for pneumothorax on this view from prior CT examination \_\_\_/CT performed today by Drschiato-Cath"* | *"The lungs are clear. The cardiomedic knob is mildly enlarged, with a small left pleural effusion and mild pulmonary edema unchanged since \_\_\_."* |
| `example5.png` | *"The lungs are clear. There is no focal consolidation, pleural effusion or pneumothorax identified on the lateral view of this study with mild pulmonary edema noted in comparison to prior radiograph from \_\_\_. The cardiomedic spine appears stable and well expanded without evidence for acute osseous abnormalities concerning pneumonia as previously described by CT scan performed earlier today at \_\_\_ hours ago (2:00 p., ET). No definite signs seen within normal limits given patient's appearance but there may be"* | *"The lungs are clear. There is no focal consolidation, pleural effusion or pneumothorax identified on the lateral view of this study with mild pulmonary edema noted in comparison to prior radiograph from \_\_\_. The cardiomedic spine appears stable and well expanded without evidence for acute osseous abnormalities concerning pneumonia as previously described by CT scan performed earlier today at \_\_\_ hours ago (2:00 p., ET)."* |

---

## 8. Final Technical Status (Stage 4 Stabilization)

- **UI & Companion Integration:** Redesigned dark glassmorphism Gradio UI (`app.py`, `ui/styles.py`, `ui/components.py`) with Three.js 3D thoracic hologram and session-isolated **Radiology AI Companion** (`agent/tools.py`, `agent/companion.py`).
- **Verification Summary (all run on CPU `torch 2.9.0+cpu`):**
  - `tests/test_agent_tools.py`: Passed (missing context, bounds validation, negation/contradiction logic, `example1.png` & `example2.jpg` real inference).
  - `tests/test_agent_companion.py`: Passed all 7 suites (env config, tool validation, mocked OpenRouter tool-calling, loop caps, HTTP 429/timeout/invalid-JSON fallback, offline mode, grounding prompt).
  - `tests/test_stage4_e2e.py` (live server `http://127.0.0.1:7860/`): Passed all 8 end-to-end checks (sample loader, missing-scan & unknown-term handling, dual-session inference, word/layer/head attention controls, 6-turn chat latency `2.75s` confirming no inference rerun, concurrent dual-session isolation, clear-chat isolation, and new-scan context reset).
- **Unresolved / Inherent Model Limitations:**
  - Trained `complete_model.safetensor` never emits `eos_token_id` (`50256`) and can generate self-contradictory text and `"___"`/`"CT from"` artifacts.
  - `classification.pth` omits `label_cols` and exhibits multi-label overlap (e.g., `No Findings` and pathology both `>= 50%`).
  - Live OpenRouter API call remains pending (`CXR_AGENT_API_KEY` not configured in environment).
  - System is a research prototype and is **not** clinically ready.
