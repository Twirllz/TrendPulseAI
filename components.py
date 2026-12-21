from __future__ import annotations

from html import escape

import streamlit as st

from src.recommendations import ActionPlan
from src.uncertainty import agreement_label, confidence_label
from src.viral_dna import ViralDNA


def hero(app_name: str, version: str) -> None:
    st.markdown(
        f"""
        <div class="tp-shell">
          <div class="tp-brandrow">
            <div class="tp-logo">⚡</div>
            <div>
              <div class="tp-kicker">VIRAL INTELLIGENCE · EARLY WARNING · DECISION SUPPORT</div>
              <div class="tp-title">{escape(app_name)}</div>
            </div>
          </div>
          <div class="tp-sub">Detect authentic momentum before raw volume makes it obvious. Separate real contagion from false hype, forecast breakout timing, trace cross-platform diffusion, explain <b>why now</b>, and turn the prediction into an action.</div>
          <span class="tp-pill"><span class="tp-live"></span> Competition build v{escape(version)}</span>
          <span class="tp-pill">RF + HistGB + XGBoost + GRU</span>
          <span class="tp-pill">1h · 3h · 6h · 12h · 24h</span>
          <span class="tp-pill">False-Hype Guard</span>
          <span class="tp-pill">SHAP / Counterfactual Explainability</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    st.markdown(
        f'<div class="tp-section"><h3>{escape(title)}</h3><p>{escape(note)}</p></div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str = "", accent: str = "cyan") -> None:
    safe_accent = accent if accent in {"cyan", "green", "amber", "red", "violet"} else "cyan"
    st.markdown(
        f'<div class="tp-kpi"><div class="tp-kpi-label">{escape(label)}</div>'
        f'<div class="tp-kpi-value tp-accent-{safe_accent}">{escape(value)}</div>'
        f'<div class="tp-kpi-sub">{escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def alert_banner(analysis) -> None:
    cls = {"high": "high", "watch": "watch", "none": "none"}.get(analysis.alert.level, "none")
    st.markdown(
        f'<div class="tp-alert {cls}"><div class="tp-alert-title">{escape(analysis.alert.label)} · {escape(analysis.alert.lifecycle)}</div>'
        f'<div class="tp-alert-copy">{escape(analysis.alert.alert_message)}</div></div>',
        unsafe_allow_html=True,
    )


def lifecycle(active: str) -> None:
    stages = ["Emerging", "Igniting", "Exploding", "Sustaining", "Cooling", "Dead"]
    blocks = "".join(
        f'<div class="tp-stage {"active" if stage == active else ""}">{escape(stage)}</div>' for stage in stages
    )
    st.markdown(f'<div class="tp-lifecycle">{blocks}</div>', unsafe_allow_html=True)


def dna_bars(dna: ViralDNA) -> None:
    rows = []
    for name, value in dna.as_dict().items():
        rows.append(
            f'<div class="tp-dna-row"><div class="tp-dna-name">{escape(name)}</div>'
            f'<div class="tp-bar"><div class="tp-fill" style="width:{max(0,min(100,value)):.1f}%"></div></div>'
            f'<div class="tp-dna-score">{value:.0f}</div></div>'
        )
    st.markdown('<div class="tp-dna">' + "".join(rows) + '</div>', unsafe_allow_html=True)


def model_agreement_card(agreement: float, confidence: float) -> None:
    a_label = agreement_label(agreement)
    c_label = confidence_label(confidence)
    warning = "Models are aligned." if a_label == "HIGH" else "Prediction confidence is reduced by model disagreement."
    st.markdown(
        f'<div class="tp-callout"><strong>Model Agreement: {escape(a_label)} — {agreement:.0%}</strong><br>'
        f'Confidence: {escape(c_label)} — {confidence:.0%}<br>{escape(warning)}</div>',
        unsafe_allow_html=True,
    )


def driver_summary(text: str) -> None:
    st.markdown(f'<div class="tp-driver">Why now? <span>{escape(text)}</span></div>', unsafe_allow_html=True)


def action_plan(plan: ActionPlan) -> None:
    st.markdown(
        f"""
        <div class="tp-plan">
          <div class="tp-plan-status">{escape(plan.status)}</div>
          <div class="tp-plan-title">{escape(plan.headline)}</div>
          <div class="tp-plan-grid">
            <div class="tp-plan-cell"><b>Recommended action</b><span>{escape(plan.primary_action)}</span></div>
            <div class="tp-plan-cell"><b>Priority platform</b><span>{escape(plan.priority_platform)}</span></div>
            <div class="tp-plan-cell"><b>Opportunity window</b><span>{escape(plan.opportunity_window)}</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for item in plan.recommendations:
        st.markdown(
            f'<div class="tp-action"><b>{escape(item.priority)} · {escape(item.action)}</b><small>{escape(item.rationale)}</small></div>',
            unsafe_allow_html=True,
        )


def callout(title: str, body: str) -> None:
    st.markdown(
        f'<div class="tp-callout"><strong>{escape(title)}</strong><br>{escape(body)}</div>',
        unsafe_allow_html=True,
    )
