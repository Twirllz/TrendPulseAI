from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerting import authenticity_score, decide_alert
from src.backtesting import run_backtest
from src.config import APP_NAME, APP_VERSION, DEEP_MODEL_PATH, METRICS_PATH, MODEL_BUNDLE_PATH
from src.data import aggregate_windows, expected_schema, load_demo, normalize_input
from src.deep_temporal import load_gru, predict_gru
from src.evidence import FRIENDLY, evidence_table, explain_decision
from src.explainability import local_feature_impacts
from src.feature_engineering import engineer_features
from src.modeling import predict_bundle_detailed
from src.pipeline import analyze_topic
from src.platform_spread import platform_spread_report
from src.recommendations import build_action_plan
from src.simulation import simulate_scenario
from src.uncertainty import agreement_label, confidence_label, member_probability_bands
from src.viral_dna import build_viral_dna, false_hype_components
from ui.charts import (
    anomaly_timeline,
    backtest_lead_chart,
    breakout_radar,
    data_coverage_heatmap,
    error_metrics_chart,
    false_hype_chart,
    forecast_cone,
    global_feature_importance,
    growth_horizon_chart,
    model_member_chart,
    model_metrics_chart,
    model_weight_chart,
    momentum_quadrant,
    platform_activity_heatmap,
    platform_lag_chart,
    platform_share_donut,
    probability_band_chart,
    replay_timeline,
    signal_river,
    signal_timeline,
    spread_sankey,
    viral_dna_radar,
    whatif_waterfall,
    why_now_chart,
)
from ui.components import (
    action_plan,
    alert_banner,
    callout,
    dna_bars,
    driver_summary,
    hero,
    kpi,
    lifecycle,
    model_agreement_card,
    section,
)
from ui.theme import apply_theme


st.set_page_config(
    page_title=f"{APP_NAME} — Viral Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_theme()


@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(MODEL_BUNDLE_PATH)


@st.cache_resource(show_spinner=False)
def load_deep_model():
    if not DEEP_MODEL_PATH.exists():
        return None, None
    try:
        return load_gru(DEEP_MODEL_PATH)
    except Exception:
        return None, None


@st.cache_data(show_spinner=False)
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def process_frame(raw: pd.DataFrame):
    normalized, report = normalize_input(raw)
    windows = aggregate_windows(normalized, freq="1h")
    features = engineer_features(windows)
    return normalized, windows, features, report


def pct(value: float, digits: int = 0) -> str:
    return f"{100 * float(value):.{digits}f}%"


def signed_pct(value: float, digits: int = 0) -> str:
    return f"{100 * float(value):+.{digits}f}%"


def select_analysis(topic_id: str, features: pd.DataFrame, bundle):
    history = features[features["topic_id"].astype(str) == str(topic_id)].sort_values("timestamp")
    deep_model, deep_payload = load_deep_model()
    deep_probability = None
    if deep_model is not None and deep_payload is not None:
        try:
            deep_probability = predict_gru(deep_model, deep_payload, history)
        except Exception:
            deep_probability = None
    return history, analyze_topic(features, topic_id, bundle, deep_probability=deep_probability)


def build_leaderboard(features: pd.DataFrame, bundle) -> pd.DataFrame:
    rows: list[dict] = []
    latest = features.sort_values(["topic_id", "timestamp"]).groupby("topic_id", group_keys=False).tail(1)
    for _, row in latest.iterrows():
        probs, growth, agreement, _ = predict_bundle_detailed(bundle, row)
        decision = decide_alert(row, probs, growth, bundle.reliability, agreement)
        rows.append(
            {
                "topic_id": str(row["topic_id"]),
                "Topic": str(row.get("topic_label", row["topic_id"])),
                "6h probability": 100 * probs[6],
                "Confidence": 100 * decision.confidence,
                "Model agreement": 100 * agreement,
                "Intensity": float(row["momentum_score"]),
                "6h growth": 100 * growth[6],
                "False-hype risk": decision.false_hype_risk,
                "Authenticity": authenticity_score(decision.false_hype_risk),
                "Stage": decision.lifecycle,
                "Alert": decision.label,
                "ETA": decision.breakout_eta_hours,
            }
        )
    board = pd.DataFrame(rows)
    board["_priority"] = board["Alert"].map({"VIRAL ALERT": 0, "WATCH": 1, "NO ALERT": 2}).fillna(3)
    return board.sort_values(["_priority", "6h probability", "Intensity"], ascending=[True, False, False]).drop(columns="_priority").reset_index(drop=True)


def topic_selector(board: pd.DataFrame, key: str) -> str:
    labels = [f"{r['Topic']}  ·  {r['Stage']}  ·  {r['6h probability']:.0f}%" for _, r in board.iterrows()]
    lookup = {label: str(board.iloc[i]["topic_id"]) for i, label in enumerate(labels)}
    chosen = st.selectbox("Select trend", labels, key=key)
    return lookup[chosen]


def driver_sentence(impacts: pd.DataFrame, analysis) -> str:
    if impacts.empty:
        return "The alert comes from the combined momentum, sharing, audience and spread pattern."
    positive = impacts[impacts["impact"] > 0].copy()
    if positive.empty:
        top = impacts.iloc[0]
        name = FRIENDLY.get(str(top["feature"]), str(top["feature"]).replace("_", " "))
        return f"{name.title()} is currently the strongest local model driver."
    names = [FRIENDLY.get(str(x), str(x).replace("_", " ")) for x in positive.head(3)["feature"]]
    joined = ", ".join(names[:-1]) + (f" and {names[-1]}" if len(names) > 1 else names[0])
    return f"The strongest breakout drivers are {joined}; together they support the {analysis.alert.lifecycle.lower()} state."


def status_accent(label: str) -> str:
    if label == "VIRAL ALERT":
        return "red"
    if label == "WATCH":
        return "amber"
    return "green"


# ------------------------- Bootstrap -------------------------
try:
    bundle = load_bundle()
    metrics = load_metrics()
except Exception as exc:
    st.error(f"Model artifacts could not be loaded: {exc}")
    st.info("Run `python scripts/train_models.py` once, then restart the dashboard.")
    st.stop()

hero(APP_NAME, APP_VERSION)

NAV_ITEMS = [
    "⚡ Pulse Board",
    "🧬 Trend X-Ray",
    "🌐 Spread Map",
    "🔮 Forecast Lab",
    "🎬 Replay Lab",
    "🧠 Model Lab",
    "⚙ Data Studio",
]
page = st.radio("Navigation", NAV_ITEMS, horizontal=True, label_visibility="collapsed")

with st.expander("Signal feed & demo controls", expanded=False):
    source = st.radio("Data source", ["Competition Demo", "Custom temporal CSV"], horizontal=True)
    story_mode = False
    if source == "Competition Demo":
        raw = load_demo()
        story_mode = st.toggle(
            "Story Mode — replay the packaged stream hour by hour",
            value=False,
            help="Useful for a 30-second competition demo. It reveals only the first N hours of the stream.",
        )
        if story_mode:
            timestamps = pd.to_datetime(raw["timestamp"])
            total_hours = int((timestamps.max() - timestamps.min()).total_seconds() / 3600) + 1
            reveal = st.slider("Replay clock · first N hours", 30, total_hours, min(58, total_hours), 1)
            cutoff = timestamps.min() + pd.Timedelta(hours=reveal - 1)
            raw = raw[timestamps <= cutoff].copy()
            st.caption(f"Replay clock: {cutoff:%d %b %Y · %H:%M}")
        else:
            st.caption("No upload is required. The competition demo is loaded from the packaged anonymous temporal stream.")
    else:
        uploaded = st.file_uploader(
            "Upload one anonymous historical temporal CSV",
            type=["csv"],
            help="This single upload becomes the data source for every workspace. There are no page-specific upload boxes.",
        )
        if uploaded is None:
            st.download_button(
                "Download input template",
                expected_schema().to_csv(index=False),
                "trendpulse_input_template.csv",
                "text/csv",
            )
            st.info("Upload one historical temporal dataset here, or switch back to Competition Demo.")
            st.stop()
        raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))

try:
    normalized, windows, features, report = process_frame(raw)
except Exception as exc:
    st.error(f"The selected data source could not be processed: {exc}")
    st.stop()

if features.empty:
    st.error("No analyzable topic windows were produced.")
    st.stop()

leaderboard = build_leaderboard(features, bundle)


# ------------------------- Pulse Board -------------------------
if page == "⚡ Pulse Board":
    top = leaderboard.iloc[0]
    high = int((leaderboard["Alert"] == "VIRAL ALERT").sum())
    watch = int((leaderboard["Alert"] == "WATCH").sum())

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        kpi("Breakout alerts", str(high), f"{watch} trends on WATCH", "red" if high else "green")
    with c2:
        kpi("Top viral potential", f"{top['6h probability']:.0f}%", str(top["Topic"]), "violet")
    with c3:
        kpi("Top authenticity", f"{top['Authenticity']:.0f}%", f"false hype {top['False-hype risk']:.0f}/100", "green")
    with c4:
        kpi("Top confidence", f"{top['Confidence']:.0f}%", agreement_label(top["Model agreement"] / 100), "cyan")
    with c5:
        eta = f"~{int(top['ETA'])}h" if pd.notna(top["ETA"]) else "—"
        kpi("Breakout ETA", eta, str(top["Stage"]), "amber")
    with c6:
        kpi("Signal coverage", f"{report.topics} topics", f"{report.platforms} platforms", "cyan")

    section("🔥 Breakout Radar", "Probability × intensity × authenticity — bubble size reflects forecast growth")
    st.plotly_chart(breakout_radar(leaderboard), use_container_width=True)

    left, right = st.columns([1.18, 0.82])
    with left:
        section("Signal River", "Top trends over time — raw mention volume remains visible beside model scores")
        top_ids = leaderboard.head(5)["topic_id"].astype(str).tolist()
        st.plotly_chart(signal_river(features, top_ids), use_container_width=True)
    with right:
        section("Priority Queue", "A decision queue, not a popularity leaderboard")
        show = leaderboard[["Topic", "Stage", "6h probability", "Authenticity", "Confidence", "False-hype risk", "Alert", "ETA"]].copy()
        show["ETA"] = show["ETA"].map(lambda x: f"~{int(x)}h" if pd.notna(x) else "—")
        st.dataframe(show.round(1), hide_index=True, use_container_width=True, height=315)

    if story_mode:
        callout(
            "Story Mode is active",
            "Move the replay clock backward and forward. The same topic can move from Emerging → Igniting → Exploding while false-hype spikes remain suppressed.",
        )


# ------------------------- Trend X-Ray -------------------------
elif page == "🧬 Trend X-Ray":
    topic_id = topic_selector(leaderboard, "xray_topic")
    history, analysis = select_analysis(topic_id, features, bundle)
    spread = platform_spread_report(normalized, topic_id, cutoff=history["timestamp"].max())
    row = analysis.row
    dna = build_viral_dna(row)
    hype_components = false_hype_components(row)
    impacts = local_feature_impacts(bundle.classifiers[6]["models"]["random_forest"], row, bundle.feature_reference, top_n=10)
    plan = build_action_plan(row, analysis.alert, spread)

    alert_banner(analysis)
    lifecycle(analysis.alert.lifecycle)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        kpi("Viral potential · 6h", pct(analysis.probabilities[6]), "Ensemble breakout probability", "violet")
    with c2:
        kpi("Authenticity", f"{authenticity_score(analysis.alert.false_hype_risk):.0f}%", analysis.alert.authenticity_label, "green")
    with c3:
        kpi("False hype risk", f"{analysis.alert.false_hype_risk:.0f}/100", "Fragility / narrow-spike guard", "red" if analysis.alert.false_hype_risk >= 55 else "amber")
    with c4:
        kpi("Confidence", f"{analysis.alert.confidence:.0%}", confidence_label(analysis.alert.confidence), "cyan")
    with c5:
        eta = f"~{analysis.alert.breakout_eta_hours}h" if analysis.alert.breakout_eta_hours is not None else "—"
        kpi("Estimated breakout", eta, analysis.alert.breakout_window, "amber")
    with c6:
        kpi("Current phase", analysis.alert.lifecycle.upper(), f"Intensity {row['momentum_score']:.0f}/100", status_accent(analysis.alert.label))

    section("🧬 Viral DNA", "A readable fingerprint of the current virality pattern")
    d1, d2 = st.columns([0.92, 1.08])
    with d1:
        dna_bars(dna)
        st.caption(f"Composite Viral DNA: {dna.composite:.0f}/100. This fingerprint summarizes behavior; it is not a second probability model.")
    with d2:
        st.plotly_chart(viral_dna_radar(dna), use_container_width=True)

    section("⚠ False-Hype Check", "High volume alone is never enough for a full alert")
    h1, h2 = st.columns([1.05, 0.95])
    with h1:
        st.plotly_chart(false_hype_chart(hype_components), use_container_width=True)
    with h2:
        auth = authenticity_score(analysis.alert.false_hype_risk)
        k1, k2 = st.columns(2)
        with k1:
            kpi("Authenticity", f"{auth:.0f}%", analysis.alert.authenticity_label, "green")
        with k2:
            kpi("Cross-platform confirmation", "YES" if row["cross_platform_presence"] >= 3 else "NOT YET", f"{row['cross_platform_presence']:.0f} active platforms", "cyan")
        k3, k4 = st.columns(2)
        with k3:
            kpi("Sustained growth", "YES" if row["trend_consistency"] >= .5 else "WEAK", f"consistency {row['trend_consistency']:.0%}", "green" if row["trend_consistency"] >= .5 else "amber")
        with k4:
            kpi("Source concentration", f"{row['source_concentration']:.0%}", "Lower is more distributed", "amber")
        verdict = "REAL / CONTAGIOUS TREND" if analysis.alert.false_hype_risk < 50 else "VERIFY BEFORE AMPLIFYING"
        callout("False-Hype Verdict", verdict)

    section("🧠 Why Now?", "Local explainability + concrete behavioral evidence")
    driver_summary(driver_sentence(impacts, analysis))
    w1, w2 = st.columns([1.08, 0.92])
    with w1:
        st.plotly_chart(why_now_chart(impacts), use_container_width=True)
    with w2:
        model_agreement_card(analysis.model_agreement, analysis.alert.confidence)
        evidence = evidence_table(row, impacts)
        st.dataframe(evidence[["signal", "value", "status"]].round(3), hide_index=True, use_container_width=True, height=320)
        for text in explain_decision(row, analysis.alert, impacts)[:4]:
            st.caption("• " + text)

    section("Signal Dynamics", "Raw volume, velocity, acceleration and anomaly remain inspectable")
    s1, s2 = st.columns(2)
    with s1:
        st.plotly_chart(signal_timeline(history), use_container_width=True)
    with s2:
        st.plotly_chart(momentum_quadrant(history), use_container_width=True)
    st.plotly_chart(anomaly_timeline(history), use_container_width=True)

    section("🎯 Action Engine", "Prediction → decision support")
    action_plan(plan)

    section("🧪 What-If Simulator", "Change interpretable signals and re-run the trained ensemble")
    q1, q2, q3, q4, q5 = st.columns(5)
    velocity_delta = q1.slider("Velocity Δ%", -50, 100, 10, 5, key="sim_vel")
    accel_delta = q2.slider("Acceleration Δ%", -50, 100, 10, 5, key="sim_acc")
    engagement_delta = q3.slider("Engagement Δ%", -50, 100, 20, 5, key="sim_eng")
    spread_delta = q4.slider("Cross-platform Δ%", -50, 100, 15, 5, key="sim_spread")
    persistence_delta = q5.slider("Persistence Δ%", -50, 100, 10, 5, key="sim_persist")
    sim = simulate_scenario(
        row,
        bundle,
        velocity_delta_pct=velocity_delta,
        acceleration_delta_pct=accel_delta,
        engagement_delta_pct=engagement_delta,
        spread_delta_pct=spread_delta,
        persistence_delta_pct=persistence_delta,
    )
    x1, x2, x3, x4 = st.columns(4)
    with x1:
        kpi("Current probability", pct(analysis.probabilities[6]), analysis.alert.label, "violet")
    with x2:
        kpi("Simulated probability", pct(sim.probabilities[6]), f"Δ {signed_pct(sim.probabilities[6] - analysis.probabilities[6])}", "cyan")
    with x3:
        kpi("Simulated confidence", pct(sim.decision.confidence), agreement_label(sim.agreement), "green")
    with x4:
        kpi("Simulated decision", sim.decision.label, f"false hype {sim.decision.false_hype_risk:.0f}/100", status_accent(sim.decision.label))
    st.plotly_chart(whatif_waterfall(analysis.probabilities[6], sim.probabilities[6]), use_container_width=True)


# ------------------------- Spread Map -------------------------
elif page == "🌐 Spread Map":
    topic_id = topic_selector(leaderboard, "spread_topic")
    history, analysis = select_analysis(topic_id, features, bundle)
    spread = platform_spread_report(normalized, topic_id, cutoff=history["timestamp"].max())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Origin platform", spread.origin_platform, "First meaningful ignition", "cyan")
    with c2:
        kpi("Platforms reached", str(len(spread.spread_path)), " → ".join(spread.spread_path[:3]) or "—", "violet")
    with c3:
        kpi("Platform diversity", f"{spread.normalized_entropy:.0%}", "Normalized entropy", "green")
    with c4:
        kpi("Source concentration", f"{spread.current_concentration:.0%}", "Lower = broader diffusion", "amber")

    section("🌐 Cross-Platform Diffusion", "Where the trend started and how it migrated")
    sankey = spread_sankey(spread)
    if sankey is not None:
        st.plotly_chart(sankey, use_container_width=True)
    else:
        callout("Single-platform signal", "There is not enough multi-platform evidence to draw a diffusion path yet.")

    p1, p2 = st.columns(2)
    with p1:
        section("Adoption Lag", "Hours after the origin platform")
        st.plotly_chart(platform_lag_chart(spread), use_container_width=True)
    with p2:
        section("Current Platform Share", "Is the attention diversified or source-concentrated?")
        st.plotly_chart(platform_share_donut(spread), use_container_width=True)

    section("Platform Activity Heatmap", "Last 48 observed hours · log-scaled mentions")
    st.plotly_chart(platform_activity_heatmap(normalized, topic_id), use_container_width=True)
    st.dataframe(spread.platform_table.round(3), hide_index=True, use_container_width=True)


# ------------------------- Forecast Lab -------------------------
elif page == "🔮 Forecast Lab":
    topic_id = topic_selector(leaderboard, "forecast_topic")
    history, analysis = select_analysis(topic_id, features, bundle)
    bands = member_probability_bands(analysis.probabilities, analysis.member_probabilities, analysis.deep_probability)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi("1h probability", pct(analysis.probabilities[1]), "Immediate breakout", "cyan")
    with c2:
        kpi("3h probability", pct(analysis.probabilities[3]), "Near-term breakout", "violet")
    with c3:
        kpi("6h probability", pct(analysis.probabilities[6]), "Primary horizon", "red" if analysis.probabilities[6] >= .75 else "amber")
    with c4:
        kpi("24h probability", pct(analysis.probabilities[24]), "Longer horizon", "violet")
    with c5:
        eta = f"~{analysis.alert.breakout_eta_hours}h" if analysis.alert.breakout_eta_hours is not None else "—"
        kpi("Breakout ETA", eta, analysis.alert.breakout_window, "amber")

    section("Forecast Cone", "Expected mention path with an uncertainty envelope from held-out growth error")
    st.plotly_chart(forecast_cone(history, analysis.forecast_frame), use_container_width=True)

    f1, f2 = st.columns(2)
    with f1:
        section("Breakout Probability Curve", "Band = disagreement range across ensemble members / GRU")
        st.plotly_chart(probability_band_chart(bands), use_container_width=True)
    with f2:
        section("Expected Growth", "Multi-horizon growth regression")
        st.plotly_chart(growth_horizon_chart(analysis.growth_forecasts), use_container_width=True)

    section("Model Ensemble Agreement", "Random Forest, HistGradientBoosting, XGBoost and GRU are shown separately")
    st.plotly_chart(model_member_chart(analysis.member_probabilities, analysis.deep_probability), use_container_width=True)
    model_agreement_card(analysis.model_agreement, analysis.alert.confidence)
    st.caption("The probability band is a model-disagreement range, not a formal statistical confidence interval. The separate Confidence score also uses held-out reliability, signal alignment and available history.")


# ------------------------- Replay Lab -------------------------
elif page == "🎬 Replay Lab":
    section("Historical Early-Warning Backtest", "Replay every window chronologically — no future features are used at prediction time")
    if source == "Competition Demo":
        st.info("The packaged replay is a reproducible synthetic competition benchmark. For a real-world historical claim, load a real temporal dataset once in Signal feed; this same page will evaluate it without changing the code.")
    else:
        st.success("Running the replay on the historical dataset loaded in Signal feed. These lead-time results therefore refer to your supplied history.")

    with st.spinner("Replaying historical windows…"):
        result = run_backtest(features, bundle)

    r1, r2, r3, r4, r5, r6 = st.columns(6)
    with r1:
        kpi("Sustained breakouts", str(result.breakout_topics), "Observed multi-window events", "red")
    with r2:
        kpi("Early WATCH hits", f"{result.early_watch_hits}/{result.breakout_topics}" if result.breakout_topics else "0/0", "Before breakout", "amber")
    with r3:
        kpi("Avg early warning", f"{result.mean_watch_lead_hours:.1f}h" if result.mean_watch_lead_hours is not None else "—", "WATCH lead time", "cyan")
    with r4:
        kpi("Median full alert lead", f"{result.median_alert_lead_hours:.1f}h" if result.median_alert_lead_hours is not None else "—", "VIRAL ALERT lead", "green")
    with r5:
        kpi("Short spikes", str(result.short_lived_spikes), f"suppressed {result.suppressed_short_spikes}", "violet")
    with r6:
        denom = max(result.short_lived_spikes, 1)
        kpi("False-hype suppression", f"{100*result.suppressed_short_spikes/denom:.0f}%", f"false high alerts {result.false_high_alert_topics}", "green")

    st.plotly_chart(backtest_lead_chart(result.summary), use_container_width=True)

    section("🎬 Model Replay", "Scrub around an observed breakout and watch the prediction evolve")
    eligible = result.summary[result.summary["observed_breakout"].notna()] if not result.summary.empty else pd.DataFrame()
    if eligible.empty:
        callout("No observed breakout found", "This dataset does not contain an event that meets the replay definition.")
    else:
        bt_topic = st.selectbox("Replay topic", eligible["topic_label"].tolist(), key="replay_topic")
        selected_summary = eligible.loc[eligible["topic_label"] == bt_topic].iloc[0]
        tid = str(selected_summary["topic_id"])
        tl = result.timeline[result.timeline["topic_id"] == tid].copy().sort_values("timestamp")
        event = pd.Timestamp(selected_summary["observed_breakout"])
        watch_time = selected_summary["first_watch"]
        alert_time = selected_summary["first_viral_alert"]
        st.plotly_chart(replay_timeline(tl, event, watch_time, alert_time), use_container_width=True)

        rel_hours = ((pd.to_datetime(tl["timestamp"]) - event).dt.total_seconds() / 3600).round().astype(int)
        candidates = tl[(rel_hours >= -12) & (rel_hours <= 6)].copy()
        candidates["relative_hour"] = ((pd.to_datetime(candidates["timestamp"]) - event).dt.total_seconds() / 3600).round().astype(int)
        if not candidates.empty:
            cursor = st.slider("Replay cursor · hours relative to breakout", int(candidates["relative_hour"].min()), int(candidates["relative_hour"].max()), min(-6, int(candidates["relative_hour"].max())), 1)
            snap = candidates.iloc[(candidates["relative_hour"] - cursor).abs().argmin()]
            t_label = f"T{cursor:+d}h" if cursor != 0 else "T+0h · BREAKOUT"
            a1, a2, a3, a4, a5 = st.columns(5)
            with a1:
                kpi("Replay time", t_label, pd.Timestamp(snap["timestamp"]).strftime("%d %b · %H:%M"), "violet")
            with a2:
                kpi("6h probability", pct(snap["probability_6h"]), str(snap["alert"]), status_accent(str(snap["alert"])))
            with a3:
                kpi("Confidence", pct(snap["confidence"]), "historical prediction", "cyan")
            with a4:
                kpi("Lifecycle", str(snap["lifecycle"]).upper(), f"intensity {snap['momentum']:.0f}/100", "amber")
            with a5:
                kpi("False hype risk", f"{snap['false_hype_risk']:.0f}/100", "historical guard", "green" if snap["false_hype_risk"] < 50 else "red")

    display_summary = result.summary.copy()
    if not display_summary.empty:
        for col in ["observed_breakout", "first_watch", "first_viral_alert"]:
            display_summary[col] = pd.to_datetime(display_summary[col], errors="coerce").dt.strftime("%d %b %Y · %H:%M").fillna("—")
        st.dataframe(display_summary.round(2), hide_index=True, use_container_width=True)


# ------------------------- Model Lab -------------------------
elif page == "🧠 Model Lab":
    deep_meta = metrics.get("deep_temporal", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi("Tabular ensemble", "3-model", "RF + HistGB + XGBoost", "violet")
    with c2:
        kpi("Deep temporal", "GRU · 12", f"held-out F1 {deep_meta.get('test_f1', 0):.3f}" if deep_meta.get("enabled") else "optional", "cyan")
    with c3:
        kpi("Forecast horizons", "5", "1 / 3 / 6 / 12 / 24h", "amber")
    with c4:
        kpi("Reliability", pct(bundle.reliability), "Held-out aggregate", "green")
    with c5:
        kpi("Explainability", "SHAP", "+ counterfactual fallback", "cyan")

    section("Competition Architecture", "ML + deep temporal + statistical guards + explainable decision support")
    st.code(
        """ANONYMOUS TEMPORAL DATA
        │
        ▼
FEATURE ENGINEERING + TOPIC CLUSTERS
        │
   ┌────┼───────────────┐
   ▼    ▼               ▼
  RF   HistGB        XGBoost          GRU (12 windows)
   └────┬───────────────┘                │
        └──────────┬─────────────────────┘
                   ▼
             MODEL ENSEMBLE
          probability + confidence
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
 FALSE-HYPE GUARD       MULTI-HORIZON FORECAST
        │                     │
        └──────────┬──────────┘
                   ▼
      LIFECYCLE + PLATFORM DIFFUSION
                   ▼
      WHY NOW + VIRAL DNA + ACTION ENGINE""",
        language="text",
    )

    m1, m2 = st.columns(2)
    with m1:
        section("Classification Performance", "Held-out chronological test split")
        st.plotly_chart(model_metrics_chart(metrics), use_container_width=True)
    with m2:
        section("Calibration & Growth Error", "Lower is better")
        st.plotly_chart(error_metrics_chart(metrics), use_container_width=True)

    m3, m4 = st.columns(2)
    with m3:
        section("6h Ensemble Weights", "Validation PR-AUC controls voting weight")
        st.plotly_chart(model_weight_chart(bundle, 6), use_container_width=True)
    with m4:
        section("Global Feature Importance", "Random Forest member · 6h horizon")
        st.plotly_chart(global_feature_importance(bundle, 6), use_container_width=True)

    records = []
    for horizon, vals in metrics.get("horizons", {}).items():
        base = metrics.get("baselines", {}).get(horizon, {})
        records.append(
            {
                "Horizon": f"{horizon}h",
                "ROC-AUC": vals.get("roc_auc"),
                "PR-AUC": vals.get("pr_auc"),
                "F1": vals.get("f1"),
                "Brier ↓": vals.get("brier"),
                "Growth MAE ↓": vals.get("growth_mae"),
                "Logistic baseline PR-AUC": base.get("pr_auc"),
            }
        )
    st.dataframe(pd.DataFrame(records).round(3), hide_index=True, use_container_width=True)


# ------------------------- Data Studio -------------------------
elif page == "⚙ Data Studio":
    section("Data Contract", "One optional upload, one pipeline, every workspace")
    callout(
        "Why a CSV exists",
        "CSV is only an optional transport for historical/competition data. The default demo needs no upload. In production, an API or collector can feed the same anonymous time-indexed schema directly; users never type likes, comments, shares or views manually.",
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        kpi("Valid rows", f"{report.rows_valid:,}", "normalized observations", "cyan")
    with d2:
        kpi("Topics", str(report.topics), "topic IDs / clusters", "violet")
    with d3:
        kpi("Platforms", str(report.platforms), "cross-source coverage", "green")
    with d4:
        span = report.end_time - report.start_time
        kpi("Time span", str(span), "observation history", "amber")

    section("Topic × Platform Coverage", "A quick check for source concentration and blind spots")
    st.plotly_chart(data_coverage_heatmap(normalized), use_container_width=True)

    section("Expected Input Schema", "Anonymous aggregated signals — identities are not required")
    st.dataframe(expected_schema(), hide_index=True, use_container_width=True)
    st.download_button("Download input template", expected_schema().to_csv(index=False), "trendpulse_input_template.csv", "text/csv")

    if report.warnings:
        for warning in report.warnings:
            st.warning(warning)
    else:
        st.success("All core signals were present. No fallback proxy was needed for the selected dataset.")

    st.markdown("#### Historical validation")
    if source == "Competition Demo":
        st.warning("The packaged benchmark is synthetic and exists for reproducible demonstration. Do not present its lead-time numbers as external real-world validation. Load real historical time-series data once in Signal feed to produce a real historical replay with the same pipeline.")
    else:
        st.success("A custom historical stream is active. Replay Lab will evaluate this same dataset chronologically and report early-warning lead time and short-spike suppression.")


st.markdown(
    f'<div class="tp-foot">{APP_NAME} v{APP_VERSION} · Python + Streamlit · anonymous temporal trend intelligence · competition build</div>',
    unsafe_allow_html=True,
)
