"""
Radiology AI Companion engine (Stage 2).

Provides an OpenAI-compatible (including OpenRouter) tool-calling assistant
that reuses the six session-scoped tools in `agent/tools.py`, plus a
deterministic Offline Tool-Only Mode when no API key is configured.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from agent.tools import (
    build_structured_summary,
    compare_report_and_classification,
    explain_medical_term,
    get_attention_summary,
    get_classification_scores,
    get_generated_report,
)

SYSTEM_PROMPT = """You are the Radiology AI Companion for CXR-Findings-AI.

Role and Safety Boundaries:
- You are an educational and research assistant, NOT a radiologist or physician.
- Never provide definitive medical diagnoses or clinical treatment advice. Always recommend qualified clinical review by a radiologist or physician.
- Clearly distinguish model-generated outputs (GPT-2 report text, DINOv3 multi-label sigmoid scores, and min-max normalized attention weights) from established medical facts.
- Never invent scan findings, disease scores, or anatomical interpretations.
- Never claim that attention maps or heatmaps prove anatomical abnormalities or disease locations; they only show decoder token-weighting over 32x32 image patches and prior text tokens.
- Explicitly point out uncertain, contradictory, placeholder ('___', 'CT from'), or truncated (EOS not reached) model outputs when present.

Tool Usage Rules:
- Always call the registered tools to inspect the current session's scan context before answering scan-specific questions.
- If no scan has been analyzed in this session, inform the user clearly and ask them to upload an X-ray and run analysis first.
- Keep responses clear, concise, and strictly grounded in the tool outputs."""

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_generated_report",
            "description": "Retrieve the current session's generated chest X-ray report text and generation metadata (word count, EOS status, placeholders).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_classification_scores",
            "description": "Retrieve the six thoracic disease labels, raw multi-label sigmoid scores (0-1), and formatted percentages for the current scan.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_report_and_classification",
            "description": "Compare generated report statements (accounting for negations and uncertainty) against the six classification scores and list inconsistencies.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_attention_summary",
            "description": "Retrieve factual cross-modal and spatial quadrant attention statistics for a selected generated word without claiming anatomical causality.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selected_word_idx": {"type": "integer", "description": "0-based index of the generated word to inspect."},
                    "layer": {"type": "integer", "description": "Transformer layer index (0-11) when mean_layers is false."},
                    "head": {"type": "integer", "description": "Attention head index (0-11) when mean_heads is false."},
                    "mean_layers": {"type": "boolean", "description": "Whether to average across all layers."},
                    "mean_heads": {"type": "boolean", "description": "Whether to average across all heads."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_medical_term",
            "description": "Look up a plain-language educational definition for a thoracic radiology term.",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "description": "The medical or radiology term to explain."},
                },
                "required": ["term"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_structured_summary",
            "description": "Build a strictly grounded structured summary combining the generated report, classification scores, consistency flags, and disclaimer.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

REGISTERED_TOOLS = {s["function"]["name"] for s in TOOL_SCHEMAS}


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for the Radiology AI Companion loaded from environment variables."""

    api_key: str = ""
    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "openai/gpt-4o-mini"
    timeout_seconds: float = 30.0
    max_tool_rounds: int = 2
    max_tool_calls_per_turn: int = 3

    @classmethod
    def from_env(cls) -> "AgentConfig":
        load_dotenv(override=False)
        api_key = os.environ.get("CXR_AGENT_API_KEY", "").strip()
        base_url = os.environ.get("CXR_AGENT_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
        model = os.environ.get("CXR_AGENT_MODEL", "openai/gpt-4o-mini").strip() or "openai/gpt-4o-mini"
        try:
            timeout = max(1.0, float(os.environ.get("CXR_AGENT_TIMEOUT", "30.0")))
        except ValueError:
            timeout = 30.0
        return cls(
            api_key=api_key,
            base_url=base_url or "https://openrouter.ai/api/v1",
            model=model,
            timeout_seconds=timeout,
        )

    @property
    def is_llm_configured(self) -> bool:
        return bool(self.api_key)


class RadiologyCompanion:
    """Session-safe Radiology AI Companion supporting OpenAI-compatible tool calling and Offline Tool-Only Mode."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        http_post: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.config = config or AgentConfig.from_env()
        self._http_post = http_post
        self._resolved_model: Optional[str] = None

    # ------------------------------------------------------------------
    # Tool validation & dispatch (never uses global scan state)
    # ------------------------------------------------------------------

    def dispatch_tool(
        self,
        tool_name: str,
        raw_arguments: Any,
        analysis_ctx: Optional[Dict[str, Any]],
        attentions: Any = None,
        attention_ui_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate tool name and arguments, then invoke the corresponding session-scoped tool."""
        if tool_name not in REGISTERED_TOOLS:
            return {"status": "error", "message": f"Unregistered tool requested: '{tool_name}'."}

        if raw_arguments is None or raw_arguments == "":
            args: Dict[str, Any] = {}
        elif isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return {"status": "invalid_arguments", "message": f"Malformed JSON arguments: {exc}"}
            if not isinstance(parsed, dict):
                return {"status": "invalid_arguments", "message": "Tool arguments must be a JSON object."}
            args = parsed
        elif isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            return {"status": "invalid_arguments", "message": "Unsupported argument type."}

        if tool_name == "get_generated_report":
            return get_generated_report(analysis_ctx)

        if tool_name == "get_classification_scores":
            return get_classification_scores(analysis_ctx)

        if tool_name == "compare_report_and_classification":
            return compare_report_and_classification(analysis_ctx)

        if tool_name == "build_structured_summary":
            return build_structured_summary(analysis_ctx)

        if tool_name == "explain_medical_term":
            term = args.get("term")
            if not isinstance(term, str) or not term.strip():
                return {"status": "invalid_arguments", "message": "'term' must be a non-empty string."}
            return explain_medical_term(term)

        if tool_name == "get_attention_summary":
            ui_state = attention_ui_state or {}
            words_gen = (analysis_ctx or {}).get("words") if isinstance(analysis_ctx, dict) else None
            word2tok = (analysis_ctx or {}).get("word2tok") if isinstance(analysis_ctx, dict) else None
            img_len = int((analysis_ctx or {}).get("img_token_len", 1024)) if isinstance(analysis_ctx, dict) else 1024

            widx = args.get("selected_word_idx", ui_state.get("selected_word_idx", 0))
            layer = args.get("layer", ui_state.get("layer", 0))
            head = args.get("head", ui_state.get("head", 0))
            mean_layers = args.get("mean_layers", ui_state.get("mean_layers", True))
            mean_heads = args.get("mean_heads", ui_state.get("mean_heads", True))

            if isinstance(widx, bool) or (widx is not None and not isinstance(widx, int)):
                return {"status": "invalid_arguments", "message": "'selected_word_idx' must be an integer."}
            if isinstance(layer, bool) or not isinstance(layer, int):
                return {"status": "invalid_arguments", "message": "'layer' must be an integer."}
            if isinstance(head, bool) or not isinstance(head, int):
                return {"status": "invalid_arguments", "message": "'head' must be an integer."}
            if not isinstance(mean_layers, bool) or not isinstance(mean_heads, bool):
                return {"status": "invalid_arguments", "message": "'mean_layers' and 'mean_heads' must be booleans."}

            return get_attention_summary(
                selected_word_idx=widx,
                attentions=attentions,
                words_gen=words_gen,
                word2tok=word2tok,
                layer=layer,
                head=head,
                mean_layers=mean_layers,
                mean_heads=mean_heads,
                img_token_len=img_len,
            )

        return {"status": "error", "message": f"Unhandled tool: '{tool_name}'."}

    # ------------------------------------------------------------------
    # HTTP call to OpenAI-compatible /chat/completions
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_rate_limit(resp: Any) -> Tuple[Optional[float], bool]:
        """Extract retryDelay (seconds) and whether daily/hard quota is exhausted."""
        retry_delay: Optional[float] = None
        raw_text = ""
        try:
            raw_text = resp.text or ""
        except Exception:
            pass

        lower = raw_text.lower()
        quota_exhausted = any(
            marker in lower for marker in ("limit: 0", "perday", "per_day", "requests per day", "billing")
        )

        # Check Retry-After header
        headers = getattr(resp, "headers", None) or {}
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra:
            try:
                retry_delay = float(ra)
            except ValueError:
                pass

        # Check Gemini error details[].retryDelay (e.g. "12s" or "4.5s")
        if retry_delay is None:
            m = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', raw_text)
            if m:
                try:
                    retry_delay = float(m.group(1))
                except ValueError:
                    pass

        return retry_delay, quota_exhausted

    def _post_once(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Any:
        if self._http_post is not None:
            return self._http_post(url, headers=headers, json=payload, timeout=self.config.timeout_seconds)
        return httpx.post(url, headers=headers, json=payload, timeout=self.config.timeout_seconds)

    def _call_chat_completions(self, messages: List[Dict[str, Any]], allow_tools: bool = True) -> Tuple[Dict[str, Any], int]:
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        active_model = self._resolved_model or self.config.model
        payload: Dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "temperature": 0.2,
        }
        if allow_tools:
            payload["tools"] = TOOL_SCHEMAS
            payload["tool_choice"] = "auto"

        calls = 1
        resp = self._post_once(url, headers, payload)

        if (
            resp.status_code == 404
            and "generativelanguage.googleapis.com" in self.config.base_url
            and active_model != "gemini-3-flash-preview"
        ):
            self._resolved_model = "gemini-3-flash-preview"
            payload = {**payload, "model": self._resolved_model}
            calls += 1
            resp = self._post_once(url, headers, payload)

        if resp.status_code == 429:
            raise RuntimeError("Rate limit exceeded (HTTP 429) from LLM API.")
        if resp.status_code in (401, 403):
            raise RuntimeError(f"Authentication failed (HTTP {resp.status_code}). Check CXR_AGENT_API_KEY.")
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM API error (HTTP {resp.status_code}).")

        try:
            data = resp.json()
        except Exception as exc:
            raise RuntimeError(f"Invalid JSON response from LLM API: {exc}") from exc

        if not isinstance(data, dict) or not data.get("choices"):
            raise RuntimeError("Invalid LLM API response: missing 'choices'.")
        return data, calls

    # ------------------------------------------------------------------
    # Offline deterministic Tool-Only Mode
    # ------------------------------------------------------------------

    def _offline_respond(
        self,
        user_message: str,
        analysis_ctx: Optional[Dict[str, Any]],
        attentions: Any,
        attention_ui_state: Optional[Dict[str, Any]],
        header_note: Optional[str] = None,
    ) -> Dict[str, Any]:
        text = (user_message or "").strip().lower()
        banner = header_note or "**Offline Mode – Local AI Tools Active**\n\n"
        tools_used: List[str] = []

        # 1. Diagnostic / reassurance questions ("Am I fine?", "Do I have a disease?", "Is my X-ray normal?")
        diagnostic_patterns = (
            r"\bam\s+i\s+(?:fine|okay|ok|healthy|sick|ill|normal)\b",
            r"\bdo\s+i\s+have\b",
            r"\bis\s+(?:my|this)\s+(?:x-?ray|scan|chest)\s+(?:normal|fine|ok|healthy|abnormal)\b",
            r"\bshould\s+i\s+(?:worry|be\s+worried)\b",
        )
        if any(re.search(pat, text) for pat in diagnostic_patterns):
            lead = (
                f"{banner}I cannot determine whether you are fine, healthy, or have a medical condition. "
                "This research model is **not** a medical diagnostic tool and cannot confirm or rule out disease.\n\n"
            )
            if not analysis_ctx or not analysis_ctx.get("report_text"):
                return {
                    "reply": lead + "Please consult a qualified physician or radiologist for medical evaluation.",
                    "mode": "offline",
                    "tool_calls_made": tools_used,
                    "error": None,
                }
            cls_res = self.dispatch_tool("get_classification_scores", {}, analysis_ctx)
            cmp_res = self.dispatch_tool("compare_report_and_classification", {}, analysis_ctx)
            tools_used.extend(["get_classification_scores", "compare_report_and_classification"])
            top2 = ", ".join(f"{s['label']} ({s['percentage']})" for s in cls_res["scores"][:2])
            flags = cmp_res.get("inconsistencies", [])
            extra = (
                f"For reference only, the current scan's top independent classifier scores are {top2}"
                + (f", and {len(flags)} inconsistency/limitation flag(s) were detected between the report and classifier." if flags else ".")
                + "\n\nPlease review these results with a qualified radiologist or physician."
            )
            return {"reply": lead + extra, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        # 2. Medical terminology & score-meaning questions (e.g., "What does 76.2% Cardiomegaly mean?")
        if "terminolog" in text or "medical term" in text:
            report_text = str((analysis_ctx or {}).get("report_text", "")).lower()
            candidate_terms = [
                "cardiomegaly", "consolidation", "pulmonary edema", "atelectasis",
                "pleural effusion", "pneumothorax", "mediastinal", "hilar", "picc", "svc",
            ]
            matched_terms = [t for t in candidate_terms if t in report_text] if report_text else candidate_terms[:6]
            if not matched_terms:
                matched_terms = candidate_terms[:6]
            entries = []
            for t in matched_terms[:6]:
                r = self.dispatch_tool("explain_medical_term", {"term": t}, analysis_ctx)
                if r.get("found"):
                    entries.append(f"- **{r['term']}**: {r['plain_language_explanation']}")
            tools_used.append("explain_medical_term")
            reply = (
                f"{banner}**Thoracic Radiology Terminology:**\n"
                + "\n".join(entries)
                + "\n\n*General educational definitions only; not medical advice.*"
            )
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        known_terms = (
            "pleural effusion", "pulmonary edema", "cardiomegaly", "consolidation",
            "atelectasis", "pneumothorax", "pneumonia", "mediastinal", "hilar",
            "edema", "opacity", "picc", "svc",
        )
        matched_known = next((t for t in known_terms if t in text), None)
        if matched_known and any(k in text for k in ("what", "mean", "explain", "define", "%", "score")):
            res = self.dispatch_tool("explain_medical_term", {"term": matched_known}, analysis_ctx)
            tools_used.append("explain_medical_term")
            pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
            score_context = ""
            if pct_match:
                score_context = (
                    f"\n\nA **{pct_match.group(1)}%** value represents an independent multi-label sigmoid "
                    "confidence score (0–100%) from the classifier—not a confirmed diagnosis. "
                )
            if analysis_ctx and analysis_ctx.get("classification_scores"):
                cls_res = self.dispatch_tool("get_classification_scores", {}, analysis_ctx)
                tools_used.append("get_classification_scores")
                cur = next((s for s in cls_res["scores"] if matched_known in s["label"].lower()), None)
                if cur:
                    score_context += f"On the current scan, the model's score for **{cur['label']}** is **{cur['percentage']}**."
            reply = (
                f"{banner}**{res['term']}**: {res['plain_language_explanation']}"
                f"{score_context}\n\n*General educational information only; consult a clinician for medical interpretation.*"
            )
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        term_match = re.search(r"(?:explain|define|what\s+is|meaning\s+of)\s+([a-z0-9\s\-]{2,40})", text)
        if term_match and not any(k in text for k in ("report", "score", "attention", "heatmap", "summary", "inconsisten", " vs ", "result", "contradict")):
            candidate = term_match.group(1).strip(" ?.!")
            res = self.dispatch_tool("explain_medical_term", {"term": candidate}, analysis_ctx)
            tools_used.append("explain_medical_term")
            if res.get("found"):
                reply = (
                    f"{banner}**{res['term']}**: {res['plain_language_explanation']}\n\n"
                    f"*{res['note']}*"
                )
            else:
                reply = f"{banner}Term `{candidate}` was not found in the local thoracic glossary."
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        if not analysis_ctx or not analysis_ctx.get("report_text"):
            res = self.dispatch_tool("get_generated_report", {}, analysis_ctx)
            tools_used.append("get_generated_report")
            return {
                "reply": f"{banner}{res['message']}",
                "mode": "offline",
                "tool_calls_made": tools_used,
                "error": None,
            }

        if any(k in text for k in ("attention", "heatmap", "overlay", "patch", "quadrant")):
            res = self.dispatch_tool("get_attention_summary", {}, analysis_ctx, attentions, attention_ui_state)
            tools_used.append("get_attention_summary")
            if res.get("status") == "ok":
                reply = (
                    f"{banner}**Attention Summary** for word `{res['selected_word']}` "
                    f"(layer={res['layer_mode']}, head={res['head_mode']}):\n"
                    f"- Image token mass (1024 patches): `{res['image_attention_mass']}` | "
                    f"Prior text mass: `{res['prior_text_attention_mass']}`\n"
                    f"- Peak patch `(row, col)`: `{res['peak_patch_row_col']}`\n"
                    f"- Quadrant mass: `{res['quadrant_image_mass']}`\n\n"
                    f"*{res['interpretation_caveat']}*"
                )
            else:
                reply = f"{banner}{res.get('message', 'Attention data unavailable.')}"
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        if any(k in text for k in ("inconsisten", "contradict", "compare", "mismatch", " vs ", "versus")):
            res = self.dispatch_tool("compare_report_and_classification", {}, analysis_ctx)
            tools_used.append("compare_report_and_classification")
            flags = res.get("inconsistencies", [])
            if flags:
                bullet = "\n".join(f"- {f}" for f in flags)
                intro = f"**Consistency Check ({len(flags)} flagged):** Yes, there are inconsistencies or limitations to note:\n{bullet}"
            else:
                intro = "**Consistency Check:** No automated inconsistencies were flagged between the report and classifier."
            reply = f"{banner}{intro}\n\n*{res['limitation_note']}*"
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        if any(k in text for k in ("score", "probab", "classif", "disease", "sigmoid")):
            res = self.dispatch_tool("get_classification_scores", {}, analysis_ctx)
            tools_used.append("get_classification_scores")
            lines = "\n".join(f"- **{s['label']}**: {s['percentage']} (sigmoid `{s['raw_sigmoid']}`)" for s in res["scores"])
            reply = f"{banner}**Classification Scores ({res['score_type']}):**\n{lines}\n\n*{res['caveat']}*"
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        if any(k in text for k in ("report", "finding", "generated text")):
            res = self.dispatch_tool("get_generated_report", {}, analysis_ctx)
            cmp_res = self.dispatch_tool("compare_report_and_classification", {}, analysis_ctx)
            tools_used.extend(["get_generated_report", "compare_report_and_classification"])
            notes = []
            if not res["eos_reached"]:
                notes.append("the text reached the token limit before an end-of-sequence marker")
            if res["placeholders_detected"] > 0:
                notes.append(f"it contains {res['placeholders_detected']} de-identification placeholder(s) (`___`)")
            flags = cmp_res.get("inconsistencies", [])
            if flags:
                notes.append(f"{len(flags)} consistency/limitation flag(s) were detected")
            note_line = f"\n\n**Notes:** {'; '.join(notes)}." if notes else ""
            reply = (
                f"{banner}**Generated Report ({res['word_count']} words):**\n"
                f"> {res['report_text']}{note_line}\n\n*{res['source_note']}*"
            )
            return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

        # Default: conversational summary from build_structured_summary
        res = self.dispatch_tool("build_structured_summary", {}, analysis_ctx)
        tools_used.append("build_structured_summary")
        scores_str = ", ".join(f"{s['label']} {s['percentage']}" for s in res["classification"])
        flags = res["consistency_flags"]
        flags_str = "\n".join(f"- {f}" for f in flags) if flags else "- None flagged"
        reply = (
            f"{banner}Here is a summary of the current scan's model outputs:\n\n"
            f"**Generated Report:** {res['generated_report']}\n\n"
            f"**Classification Scores:** {scores_str}\n\n"
            f"**Flagged Inconsistencies / Limitations:**\n{flags_str}\n\n"
            f"*{res['disclaimer']}*"
        )
        return {"reply": reply, "mode": "offline", "tool_calls_made": tools_used, "error": None}

    # ------------------------------------------------------------------
    # Main conversational entry point
    # ------------------------------------------------------------------

    def respond(
        self,
        user_message: str,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        analysis_ctx: Optional[Dict[str, Any]] = None,
        attentions: Any = None,
        attention_ui_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process one user turn with session-scoped context, tool calling, and safe fallbacks."""
        cleaned_msg = (user_message or "").strip()
        if not cleaned_msg:
            return {
                "reply": "Please enter a question about the current chest X-ray analysis or a radiology term.",
                "mode": "offline" if not self.config.is_llm_configured else "llm",
                "tool_calls_made": [],
                "api_calls_made": 0,
                "error": None,
            }

        if not self.config.is_llm_configured:
            off = self._offline_respond(cleaned_msg, analysis_ctx, attentions, attention_ui_state)
            off["api_calls_made"] = 0
            return off

        system_content = SYSTEM_PROMPT
        if analysis_ctx and analysis_ctx.get("report_text"):
            snapshot = build_structured_summary(analysis_ctx)
            system_content += (
                "\n\n[CURRENT_SCAN_CONTEXT]\n"
                + json.dumps(snapshot)
                + "\nAnswer directly from [CURRENT_SCAN_CONTEXT] in one response whenever possible; "
                "only call a tool if you need data not in this snapshot (such as get_attention_summary or explain_medical_term)."
            )
        else:
            system_content += "\n\n[CURRENT_SCAN_CONTEXT]\n{\"status\": \"no_scan_analyzed\"}"

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_content}]
        for item in (chat_history or [])[-8:]:
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": cleaned_msg})

        tool_calls_made: List[str] = []
        total_tool_calls = 0
        api_calls_made = 0

        try:
            for _ in range(self.config.max_tool_rounds):
                allow_tools = total_tool_calls < self.config.max_tool_calls_per_turn
                data, calls = self._call_chat_completions(messages, allow_tools=allow_tools)
                api_calls_made += calls
                msg = data["choices"][0].get("message") or {}
                tool_calls = msg.get("tool_calls") or []

                if not tool_calls:
                    content = (msg.get("content") or "").strip()
                    if not content:
                        content = "No response text was returned by the model."
                    return {
                        "reply": content,
                        "mode": "llm",
                        "tool_calls_made": tool_calls_made,
                        "api_calls_made": api_calls_made,
                        "error": None,
                    }

                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
                if "extra_content" in msg:
                    assistant_msg["extra_content"] = msg["extra_content"]
                messages.append(assistant_msg)

                for tc in tool_calls:
                    if total_tool_calls >= self.config.max_tool_calls_per_turn:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", "limit"),
                                "content": json.dumps(
                                    {"status": "limit_reached", "message": "Tool-call limit reached for this turn."}
                                ),
                            }
                        )
                        continue

                    fn_info = tc.get("function") or {}
                    fn_name = str(fn_info.get("name", ""))
                    fn_args = fn_info.get("arguments", "{}")
                    result = self.dispatch_tool(fn_name, fn_args, analysis_ctx, attentions, attention_ui_state)
                    tool_calls_made.append(fn_name)
                    total_tool_calls += 1

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{total_tool_calls}"),
                            "content": json.dumps(result),
                        }
                    )

            # Max rounds exhausted: request final answer without tools
            final_data, final_calls = self._call_chat_completions(messages, allow_tools=False)
            api_calls_made += final_calls
            final_msg = (final_data["choices"][0].get("message") or {}).get("content") or ""
            return {
                "reply": final_msg.strip() or "Tool-call round limit reached without a final summary.",
                "mode": "llm",
                "tool_calls_made": tool_calls_made,
                "api_calls_made": api_calls_made,
                "error": None,
            }
        except (httpx.TimeoutException, httpx.RequestError, RuntimeError) as exc:
            note = "**Offline Mode – Local AI Tools Active**\n\n"
            fallback = self._offline_respond(
                cleaned_msg, analysis_ctx, attentions, attention_ui_state, header_note=note
            )
            fallback["mode"] = "error_fallback"
            fallback["api_calls_made"] = api_calls_made
            fallback["error"] = str(exc)
            return fallback
