"""
Reusable HTML renderers for the CXR-Findings-AI 3D Anatomical Interface.
Palette: midnight navy, charcoal, electric blue, icy cyan, subtle violet.
All metrics and predictions are rendered strictly from real model outputs.
"""

import html
from typing import List, Tuple


NAV_HTML = """
<div class="cxr-nav">
  <div class="cxr-brand">
    <span class="cxr-brand-dot"></span>
    <span>CXR-Findings-AI</span>
  </div>
  <div class="cxr-nav-links">
    <a href="#cxr-features">Capabilities</a>
    <a href="#cxr-workspace">Analysis Workstation</a>
    <a href="#cxr-companion-panel">AI Companion</a>
  </div>
  <span class="cxr-pill-badge">DINOv3 + Modified GPT-2</span>
</div>
"""

HERO_LEFT_HTML = """
<div class="cxr-hero-left" id="cxr-features">
  <div class="cxr-eyebrow">3D Thoracic Imaging Intelligence</div>
  <h1 class="cxr-hero-title">
    See <span class="cxr-accent-text">Beyond</span> the Image.<br>
    Understand Every <span class="cxr-accent-text">Detail</span>.
  </h1>
  <p class="cxr-hero-desc">
    AI-assisted chest X-ray workstation combining multimodal radiology findings generation,
    multi-label thoracic disease classification, and layer-by-layer cross-modal attention mapping.
  </p>
  <div class="cxr-cta-group">
    <a class="cxr-btn-primary" href="#cxr-workspace">Analyze X-Ray &rarr;</a>
    <a class="cxr-btn-secondary" href="#cxr-attention-panel">Explore Attention Maps</a>
  </div>
  <div class="cxr-feature-pills">
    <div class="cxr-feature-pill">
      <div class="cxr-feature-pill-title">AI Findings Generation</div>
      <div class="cxr-feature-pill-sub">Multimodal GPT-2 decoder</div>
    </div>
    <div class="cxr-feature-pill">
      <div class="cxr-feature-pill-title">Disease Classification</div>
      <div class="cxr-feature-pill-sub">6 thoracic sigmoid scores</div>
    </div>
    <div class="cxr-feature-pill">
      <div class="cxr-feature-pill-title">Visual Attention Analysis</div>
      <div class="cxr-feature-pill-sub">32&times;32 patch heatmaps</div>
    </div>
  </div>
</div>
"""

HERO_CENTER_HTML = """
<div id="cxr-holo-wrap">
  <div id="cxr-holo-stage"></div>
  <div class="holo-scan-overlay">3D THORACIC LUNGS // 32&times;32 PATCH GRID</div>
</div>
"""


def render_hero_status(sorted_preds: List[Tuple[str, float]] | None = None, report_text: str | None = None) -> str:
    """Render the floating AI workstation panel with real state or real inference results."""
    if not sorted_preds:
        return """
        <div class="cxr-hero-card">
          <div class="cxr-hero-card-hdr">
            <span>Radiology Workstation</span>
            <span class="cxr-live-dot">Models Ready</span>
          </div>
          <p style="font-size:0.86rem;color:#cbd5e1;line-height:1.58;margin:0 0 14px 0;">
            Upload a chest radiograph or load a sample in the workstation below to run real-time
            findings generation, 6-class probability scoring, and cross-modal attention inspection.
          </p>
          <div style="border-top:1px solid rgba(148,163,184,0.16);padding-top:12px;display:grid;gap:8px;font-size:0.78rem;color:#94a3b8;">
            <div style="display:flex;justify-content:space-between;"><span>Generator Checkpoint</span><span style="color:#67e8f9;">complete_model.safetensor</span></div>
            <div style="display:flex;justify-content:space-between;"><span>Classifier Checkpoint</span><span style="color:#67e8f9;">classification.pth</span></div>
            <div style="display:flex;justify-content:space-between;"><span>Attention Grid</span><span style="color:#a78bfa;">1024 tokens (32&times;32)</span></div>
          </div>
        </div>
        """

    top_rows = []
    for label, prob in sorted_preds[:3]:
        pct = max(0.0, min(100.0, prob * 100.0))
        top_rows.append(
            f"""
            <div class="cxr-score-row">
              <div class="cxr-score-meta">
                <span>{html.escape(label)}</span>
                <span class="cxr-score-pct">{pct:.1f}%</span>
              </div>
              <div class="cxr-score-track"><div class="cxr-score-fill" style="width:{pct:.1f}%;"></div></div>
            </div>
            """
        )

    excerpt = html.escape((report_text or "").strip())
    if len(excerpt) > 190:
        excerpt = excerpt[:187].rstrip() + "..."

    return f"""
    <div class="cxr-hero-card">
      <div class="cxr-hero-card-hdr">
        <span>Latest Analysis</span>
        <span class="cxr-live-dot">Complete</span>
      </div>
      {''.join(top_rows)}
      <div style="border-top:1px solid rgba(148,163,184,0.16);margin-top:12px;padding-top:10px;">
        <div style="font-size:0.70rem;text-transform:uppercase;letter-spacing:0.08em;color:#60a5fa;margin-bottom:4px;">Generated Excerpt</div>
        <div style="font-size:0.81rem;color:#cbd5e1;line-height:1.45;">{excerpt or 'No text generated.'}</div>
      </div>
    </div>
    """


def render_classification_bars(sorted_preds: List[Tuple[str, float]] | None = None) -> str:
    """Render compact glassmorphism score bars for all 6 multi-label sigmoid probabilities."""
    if not sorted_preds:
        return """
        <div class="cxr-report-card" style="color:#94a3b8;">
          <div class="cxr-report-label">Disease Probability (Multi-Label Sigmoid)</div>
          Run analysis on an X-ray to view disease probability scores.
        </div>
        """

    rows = []
    for label, prob in sorted_preds:
        pct = max(0.0, min(100.0, prob * 100.0))
        rows.append(
            f"""
            <div class="cxr-score-row">
              <div class="cxr-score-meta">
                <span>{html.escape(label)}</span>
                <span class="cxr-score-pct">{pct:.1f}%</span>
              </div>
              <div class="cxr-score-track"><div class="cxr-score-fill" style="width:{pct:.1f}%;"></div></div>
            </div>
            """
        )

    return f"""
    <div class="cxr-report-card">
      <div class="cxr-report-label">Disease Probability (Independent Sigmoid Scores)</div>
      {''.join(rows)}
    </div>
    """


def render_report_card(report_text: str | None = None) -> str:
    """Render the generated radiology findings in a readable dark glassmorphism card."""
    if not report_text:
        return """
        <div class="cxr-report-card" style="color:#94a3b8;">
          <div class="cxr-report-label">Generated Findings Report</div>
          Upload a chest X-ray and click <strong>Analyze X-Ray &amp; Classify</strong> to generate findings.
        </div>
        """
    return f"""
    <div class="cxr-report-card">
      <div class="cxr-report-label">Generated Findings Report</div>
      <div>{html.escape(report_text.strip())}</div>
    </div>
    """
