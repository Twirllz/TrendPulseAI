from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .alerting import AlertDecision, decide_alert
from .feature_engineering import engineer_features
from .forecasting import make_forecast_frame
from .modeling import ModelBundle, predict_bundle_detailed


@dataclass
class TopicAnalysis:
    topic_id: str
    topic_label: str
    row: pd.Series
    probabilities: dict[int, float]
    growth_forecasts: dict[int, float]
    alert: AlertDecision
    forecast_frame: pd.DataFrame
    model_agreement: float
    member_probabilities: dict[int, dict[str, float]]
    deep_probability: float | None = None


def latest_topic_rows(features: pd.DataFrame) -> pd.DataFrame:
    return (
        features.sort_values(["topic_id", "timestamp"])
        .groupby("topic_id", as_index=False, group_keys=False)
        .tail(1)
        .sort_values("momentum_score", ascending=False)
        .reset_index(drop=True)
    )


def analyze_topic(
    features: pd.DataFrame,
    topic_id: str,
    bundle: ModelBundle,
    deep_probability: float | None = None,
) -> TopicAnalysis:
    history = features[features["topic_id"].astype(str) == str(topic_id)].sort_values("timestamp")
    if history.empty:
        raise ValueError(f"Unknown topic_id: {topic_id}")
    row = history.iloc[-1].copy()
    probabilities, growth, agreement, members = predict_bundle_detailed(bundle, row)

    # Deep temporal model is a supporting 6h signal, not a replacement for the calibrated tabular ensemble.
    if deep_probability is not None and 6 in probabilities:
        tabular_p = probabilities[6]
        probabilities[6] = float(0.82 * tabular_p + 0.18 * deep_probability)
        deep_agreement = 1.0 - min(abs(tabular_p - deep_probability) / 0.50, 1.0)
        agreement = float(0.85 * agreement + 0.15 * deep_agreement)

    growth_mae = {
        int(h): float(bundle.metrics["horizons"][str(h)].get("growth_mae", 0.28))
        for h in growth
    }
    alert = decide_alert(
        row,
        probabilities,
        growth,
        model_reliability=bundle.reliability,
        model_agreement=agreement,
    )
    forecast = make_forecast_frame(history, growth, growth_mae)
    return TopicAnalysis(
        topic_id=str(row["topic_id"]),
        topic_label=str(row.get("topic_label", row["topic_id"])),
        row=row,
        probabilities=probabilities,
        growth_forecasts=growth,
        alert=alert,
        forecast_frame=forecast,
        model_agreement=agreement,
        member_probabilities=members,
        deep_probability=deep_probability,
    )


def prepare_features(windowed: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(windowed)
