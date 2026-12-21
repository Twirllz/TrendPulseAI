from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AlertDecision:
    level: str
    label: str
    reason: str
    false_hype_risk: float
    confidence: float
    lifecycle: str
    breakout_window: str
    breakout_eta_hours: int | None
    alert_message: str
    authenticity_label: str

    def to_dict(self) -> dict:
        return asdict(self)


def false_hype_risk(row: pd.Series) -> float:
    """Estimate whether a spike is narrow, fragile, or likely to fade.

    This is a *false-hype risk* score, not a bot/fraud accusation. It uses only
    anonymous aggregate behavior: diversity, sharing, user expansion, persistence,
    source concentration and deceleration.
    """
    anomaly = float(row.get("z_score", 0.0))
    share = float(row.get("share_ratio", 0.0))
    user_growth = float(row.get("unique_user_growth", 0.0))
    platforms = float(row.get("cross_platform_presence", 1.0))
    spread_growth = float(row.get("platform_spread_growth", 0.0))
    entropy = float(row.get("platform_entropy", 0.0))
    concentration = float(row.get("source_concentration", 1.0))
    consistency = float(row.get("trend_consistency", 0.0))
    acceleration = float(row.get("acceleration", 0.0))

    spike_without_contagion = np.clip((anomaly - 1.5) / 4.0, 0, 1) * (1 - np.clip(entropy, 0, 1))
    weak_sharing = 1 - np.clip(share / 0.20, 0, 1)
    weak_users = 1 - np.clip((user_growth + 0.05) / 0.75, 0, 1)
    narrow_platforms = 1 - np.clip((platforms - 1) / 3.0, 0, 1)
    concentrated = np.clip((concentration - 0.45) / 0.50, 0, 1)
    no_spread = 1 - np.clip((spread_growth + 0.25) / 1.25, 0, 1)
    inconsistent = 1 - np.clip(consistency, 0, 1)
    decelerating = np.clip(-acceleration / 1.5, 0, 1)

    risk = 100 * (
        0.18 * spike_without_contagion
        + 0.17 * weak_sharing
        + 0.16 * weak_users
        + 0.12 * narrow_platforms
        + 0.12 * concentrated
        + 0.08 * no_spread
        + 0.10 * inconsistent
        + 0.07 * decelerating
    )
    return float(np.clip(risk, 0, 100))


def authenticity_score(risk: float) -> float:
    """Convert false-hype risk to an intuitive 0..100 authenticity score."""
    return float(np.clip(100.0 - float(risk), 0.0, 100.0))


def authenticity_label(risk: float) -> str:
    if risk < 35:
        return "Likely organic / contagious"
    if risk < 50:
        return "Mixed signal — verify"
    return "Likely short-lived / narrow hype"


def lifecycle_stage(row: pd.Series, probability: float) -> str:
    """Map the current state to the competition lifecycle vocabulary."""
    momentum = float(row.get("momentum_score", 0.0))
    growth = float(row.get("mention_growth_rate", 0.0))
    acceleration = float(row.get("acceleration", 0.0))
    z = float(row.get("z_score", 0.0))
    consistency = float(row.get("trend_consistency", 0.0))

    age = float(row.get("topic_age", 0.0))

    # Dead is intentionally conservative: a mature topic must be low-momentum,
    # persistently shrinking, and no longer statistically unusual.
    if age >= 24 and growth < -0.12 and acceleration <= 0 and momentum < 24 and consistency < 0.30 and z < 0.8:
        return "Dead"
    if growth < -0.10 and acceleration <= 0 and momentum < 60:
        return "Cooling"
    if (probability >= 0.78 and momentum >= 68) or (z >= 2.2 and growth >= 0.25 and momentum >= 64):
        return "Exploding"
    if growth >= 0.06 and acceleration > 0.08 and momentum >= 50:
        return "Igniting"
    if consistency >= 0.55 and momentum >= 48 and growth >= -0.05:
        return "Sustaining"
    return "Emerging"


def breakout_eta(probabilities: dict[int, float], growth_forecasts: dict[int, float]) -> int | None:
    for horizon in sorted(probabilities):
        p = float(probabilities[horizon])
        g = float(growth_forecasts.get(horizon, 0.0))
        # Near-term probability can justify an ETA even before the growth regressor is extremely bullish.
        if (p >= 0.72 and g >= 0.22) or p >= 0.84:
            return int(horizon)
    return None


def breakout_window(probabilities: dict[int, float], growth_forecasts: dict[int, float]) -> str:
    eta = breakout_eta(probabilities, growth_forecasts)
    if eta is not None:
        if eta <= 1:
            return "within ~1 hour"
        previous = max([h for h in probabilities if h < eta], default=0)
        return f"~{max(1, previous)}–{eta} hours"
    if max(probabilities.values(), default=0.0) >= 0.55:
        return "watch the next 24 hours"
    return "no breakout expected"


def decide_alert(
    row: pd.Series,
    probabilities: dict[int, float],
    growth_forecasts: dict[int, float],
    model_reliability: float,
    model_agreement: float | None = None,
) -> AlertDecision:
    p6 = float(probabilities.get(6, max(probabilities.values(), default=0.0)))
    p3 = float(probabilities.get(3, p6))
    momentum = float(row.get("momentum_score", 0.0))
    risk = false_hype_risk(row)

    signal_alignment = 1.0 - abs(p6 - momentum / 100.0)
    agreement = 0.75 if model_agreement is None else float(np.clip(model_agreement, 0, 1))
    history_conf = float(np.clip(float(row.get("topic_age", 0.0)) / 12.0, 0.45, 1.0))
    confidence = float(np.clip(
        0.48 * model_reliability + 0.24 * agreement + 0.18 * signal_alignment + 0.10 * history_conf,
        0, 1,
    ))

    lifecycle = lifecycle_stage(row, p6)
    eta = breakout_eta(probabilities, growth_forecasts)
    window = breakout_window(probabilities, growth_forecasts)
    auth = authenticity_label(risk)

    share_ok = float(row.get("share_ratio", 0.0)) >= 0.05
    spread_ok = float(row.get("platform_growth_count", 0.0)) >= 2 or float(row.get("cross_platform_presence", 0.0)) >= 3
    persistent = float(row.get("trend_consistency", 0.0)) >= 0.50

    high = (
        (p6 >= 0.74 or p3 >= 0.78)
        and momentum >= 63
        and risk < 58
        and confidence >= 0.58
        and share_ok
        and spread_ok
        and persistent
    )

    if high:
        msg = (
            f"High-priority alert: this trend is likely to break out {window}. "
            f"6h probability {p6:.0%}, model confidence {confidence:.0%}."
        )
        return AlertDecision(
            level="high", label="VIRAL ALERT",
            reason="Probability, momentum, sharing, persistence and cross-platform spread agree while false-hype risk stays acceptable.",
            false_hype_risk=risk, confidence=confidence, lifecycle=lifecycle,
            breakout_window=window, breakout_eta_hours=eta, alert_message=msg,
            authenticity_label=auth,
        )

    if p6 >= 0.52 or p3 >= 0.56 or momentum >= 48:
        msg = (
            f"Watch closely: early momentum is meaningful, but the evidence is not strong enough for a full alert. "
            f"Current 6h probability {p6:.0%}; confidence {confidence:.0%}."
        )
        return AlertDecision(
            level="watch", label="WATCH",
            reason="Some early-warning signals are active, but confidence, spread or false-hype checks are not yet strong enough.",
            false_hype_risk=risk, confidence=confidence, lifecycle=lifecycle,
            breakout_window=window, breakout_eta_hours=eta, alert_message=msg,
            authenticity_label=auth,
        )

    return AlertDecision(
        level="none", label="NO ALERT",
        reason="Current growth signals do not justify an alert.",
        false_hype_risk=risk, confidence=confidence, lifecycle=lifecycle,
        breakout_window=window, breakout_eta_hours=eta,
        alert_message=f"No alert: current breakout probability is {p6:.0%} with {confidence:.0%} model confidence.",
        authenticity_label=auth,
    )
