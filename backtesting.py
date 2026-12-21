from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alerting import decide_alert
from .modeling import ModelBundle, predict_frame_detailed


@dataclass(frozen=True)
class BacktestResult:
    summary: pd.DataFrame
    timeline: pd.DataFrame
    median_watch_lead_hours: float | None
    median_alert_lead_hours: float | None
    mean_watch_lead_hours: float | None
    mean_alert_lead_hours: float | None
    breakout_topics: int
    short_lived_spikes: int
    early_watch_hits: int
    early_alert_hits: int
    false_high_alert_topics: int
    suppressed_short_spikes: int


def detect_observed_breakout(history: pd.DataFrame) -> pd.Timestamp | None:
    """Find the first realized level-shift after a stable baseline period.

    The event definition uses observed history only. It deliberately requires a
    multi-window level shift so one noisy early point is not labeled a breakout.
    """
    h = history.sort_values("timestamp").reset_index(drop=True).copy()
    if len(h) < 30:
        return None
    baseline_mask = h["topic_age"] < 24
    baseline = float(h.loc[baseline_mask, "mentions"].median()) if baseline_mask.any() else float(h["mentions"].iloc[:24].median())
    smooth = h["mentions"].rolling(3, min_periods=3).mean()
    mask = (
        (h["topic_age"] >= 24)
        & (smooth >= max(10.0, 2.5 * max(baseline, 1.0)))
        & (h["momentum_score"] >= 58)
        & (h["trend_consistency"] >= 0.50)
    )
    if mask.any():
        return pd.Timestamp(h.loc[mask, "timestamp"].iloc[0])
    return None


def classify_observed_event(history: pd.DataFrame, event_time: pd.Timestamp | None) -> str:
    if event_time is None:
        return "No breakout"
    h = history.sort_values("timestamp").reset_index(drop=True)
    idxs = h.index[pd.to_datetime(h["timestamp"]) == pd.Timestamp(event_time)].tolist()
    if not idxs:
        return "No breakout"
    i = idxs[0]
    post = h.iloc[i:min(len(h), i + 13)]
    baseline = h.loc[h["topic_age"] < 24, "mentions"]
    if baseline.empty or len(post) < 4:
        return "Observed spike"
    initial_level = max(float(baseline.median()), 1.0)
    post_level = float(post["mentions"].median())
    share = float(post["share_ratio"].median())
    platforms = float(post["cross_platform_presence"].median())
    # A real breakout should remain well above its initial baseline and propagate through
    # sharing across several platforms. Narrow low-share spikes are labeled short-lived.
    sustained = post_level >= 1.70 * initial_level and share >= 0.055 and platforms >= 3
    return "Sustained breakout" if sustained else "Short-lived spike"


def _lead_hours(event_time: pd.Timestamp, signal_time: pd.Timestamp | None) -> float | None:
    if signal_time is None or signal_time > event_time:
        return None
    return float((event_time - signal_time).total_seconds() / 3600.0)


def run_backtest(
    features: pd.DataFrame,
    bundle: ModelBundle,
    min_history: int = 12,
    lead_window_hours: int = 24,
) -> BacktestResult:
    """Chronological replay with a bounded pre-breakout evaluation window.

    Limiting lead-time measurement to the final ``lead_window_hours`` prevents a
    random weak signal days earlier from being credited as an early warning.
    """
    summary_rows: list[dict] = []
    timeline_rows: list[dict] = []

    scored = features.copy()
    batch = predict_frame_detailed(bundle, scored)
    for col in batch.columns:
        scored[col] = batch[col]

    for topic_id, history in scored.groupby("topic_id", sort=False):
        history = history.sort_values("timestamp").reset_index(drop=True)
        event_time = detect_observed_breakout(history)
        event_type = classify_observed_event(history, event_time)
        watch_times: list[pd.Timestamp] = []
        high_times: list[pd.Timestamp] = []

        for i in range(min_history - 1, len(history)):
            row = history.iloc[i]
            probabilities = {h: float(row[f"prob_{h}h"]) for h in bundle.classifiers}
            growth = {h: float(row[f"growth_{h}h"]) for h in bundle.regressors}
            decision = decide_alert(row, probabilities, growth, bundle.reliability, float(row["model_agreement"]))
            ts = pd.Timestamp(row["timestamp"])

            credible_watch = (
                decision.level in {"watch", "high"}
                and float(row.get("momentum_score", 0.0)) >= 45
                and float(row.get("trend_consistency", 0.0)) >= 0.50
            )
            if credible_watch:
                watch_times.append(ts)
            if decision.level == "high":
                high_times.append(ts)

            timeline_rows.append({
                "topic_id": str(topic_id),
                "topic_label": str(row.get("topic_label", topic_id)),
                "timestamp": ts,
                "mentions": float(row["mentions"]),
                "probability_6h": float(probabilities.get(6, 0.0)),
                "confidence": float(decision.confidence),
                "momentum": float(row.get("momentum_score", 0.0)),
                "alert": decision.label,
                "lifecycle": decision.lifecycle,
                "false_hype_risk": float(decision.false_hype_risk),
                "is_observed_breakout": bool(event_time is not None and ts == event_time),
            })

        first_watch: pd.Timestamp | None = None
        first_high: pd.Timestamp | None = None
        event_high = False
        any_high = bool(high_times)
        if event_time is not None:
            start_time = event_time - pd.Timedelta(hours=lead_window_hours)
            eligible_watch = [t for t in watch_times if start_time <= t <= event_time]
            eligible_high = [t for t in high_times if start_time <= t <= event_time]
            first_watch = min(eligible_watch) if eligible_watch else None
            first_high = min(eligible_high) if eligible_high else None
            event_high = any((start_time <= t <= event_time + pd.Timedelta(hours=6)) for t in high_times)

        watch_lead = _lead_hours(event_time, first_watch) if event_time is not None else None
        alert_lead = _lead_hours(event_time, first_high) if event_time is not None else None
        summary_rows.append({
            "topic_id": str(topic_id),
            "topic_label": str(history.iloc[-1].get("topic_label", topic_id)),
            "event_type": event_type,
            "observed_breakout": event_time,
            "first_watch": first_watch,
            "first_viral_alert": first_high,
            "watch_lead_hours": watch_lead,
            "alert_lead_hours": alert_lead,
            "detected_before_breakout": watch_lead is not None,
            "high_alert_before_breakout": alert_lead is not None,
            "any_high_alert": any_high,
            "high_alert_near_event": event_high,
        })

    summary = pd.DataFrame(summary_rows)
    timeline = pd.DataFrame(timeline_rows)
    sustained = summary[summary["event_type"] == "Sustained breakout"] if not summary.empty else summary
    short = summary[summary["event_type"] == "Short-lived spike"] if not summary.empty else summary
    watch_values = sustained["watch_lead_hours"].dropna().to_numpy(dtype=float) if not sustained.empty else np.array([])
    alert_values = sustained["alert_lead_hours"].dropna().to_numpy(dtype=float) if not sustained.empty else np.array([])
    no_breakout_false = summary[(summary["event_type"] == "No breakout") & summary["any_high_alert"]] if not summary.empty else summary
    short_false = short[short["high_alert_near_event"]] if not short.empty else short
    suppressed = short[~short["high_alert_near_event"]] if not short.empty else short

    return BacktestResult(
        summary=summary,
        timeline=timeline,
        median_watch_lead_hours=float(np.median(watch_values)) if len(watch_values) else None,
        median_alert_lead_hours=float(np.median(alert_values)) if len(alert_values) else None,
        mean_watch_lead_hours=float(np.mean(watch_values)) if len(watch_values) else None,
        mean_alert_lead_hours=float(np.mean(alert_values)) if len(alert_values) else None,
        breakout_topics=int(len(sustained)),
        short_lived_spikes=int(len(short)),
        early_watch_hits=int(sustained["detected_before_breakout"].sum()) if not sustained.empty else 0,
        early_alert_hits=int(sustained["high_alert_before_breakout"].sum()) if not sustained.empty else 0,
        false_high_alert_topics=int(len(no_breakout_false) + len(short_false)),
        suppressed_short_spikes=int(len(suppressed)),
    )

