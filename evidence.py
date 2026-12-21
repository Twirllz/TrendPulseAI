from __future__ import annotations

import pandas as pd

from .alerting import AlertDecision


FRIENDLY = {
    "mention_growth_rate": "Mention growth",
    "acceleration": "Growth acceleration",
    "share_ratio": "Share ratio",
    "share_velocity": "Share velocity",
    "unique_user_growth": "Unique-user growth",
    "engagement_velocity": "Engagement velocity",
    "z_score": "Activity anomaly (z-score)",
    "cross_platform_presence": "Cross-platform presence",
    "platform_growth_count": "Growing platforms",
    "platform_entropy": "Platform diversity",
    "source_concentration": "Source concentration",
    "trend_consistency": "Growth consistency",
    "sentiment_change": "Sentiment shift",
    "momentum_score": "Trend intensity",
}


def evidence_table(row: pd.Series, impacts: pd.DataFrame | None = None) -> pd.DataFrame:
    impact_map: dict[str, float] = {}
    if impacts is not None and not impacts.empty:
        impact_map = {str(r["feature"]): float(r["impact"]) for _, r in impacts.iterrows()}

    signals = [
        ("mention_growth_rate", float(row.get("mention_growth_rate", 0.0)), "> +15% is meaningful acceleration in attention"),
        ("acceleration", float(row.get("acceleration", 0.0)), "positive means growth itself is speeding up"),
        ("share_ratio", float(row.get("share_ratio", 0.0)), "high sharing indicates content is propagating rather than only being viewed"),
        ("unique_user_growth", float(row.get("unique_user_growth", 0.0)), "new participants reduce the chance that one small group creates the whole spike"),
        ("cross_platform_presence", float(row.get("cross_platform_presence", 0.0)), "simultaneous source spread is a strong contagion signal"),
        ("z_score", float(row.get("z_score", 0.0)), "measures how abnormal the current activity is versus the topic's own history"),
        ("trend_consistency", float(row.get("trend_consistency", 0.0)), "sustained positive windows are more trustworthy than one burst"),
        ("source_concentration", float(row.get("source_concentration", 1.0)), "lower concentration means attention is less dependent on one source"),
    ]
    rows = []
    for feature, value, meaning in signals:
        model_impact = impact_map.get(feature)
        if feature == "source_concentration":
            signal_direction = "supportive" if value < 0.60 else "risk"
        elif feature in {"share_ratio", "trend_consistency"}:
            signal_direction = "supportive" if value >= 0.08 else "weak"
        elif feature == "cross_platform_presence":
            signal_direction = "supportive" if value >= 3 else "weak"
        elif feature == "z_score":
            signal_direction = "supportive" if value >= 1.5 else "normal"
        else:
            signal_direction = "supportive" if value > 0 else "weak"
        rows.append({
            "signal": FRIENDLY.get(feature, feature),
            "value": value,
            "status": signal_direction,
            "model_impact": model_impact,
            "why_it_matters": meaning,
        })
    return pd.DataFrame(rows)


def explain_decision(row: pd.Series, alert: AlertDecision, impacts: pd.DataFrame | None = None) -> list[str]:
    messages: list[str] = []
    g = float(row.get("mention_growth_rate", 0.0))
    a = float(row.get("acceleration", 0.0))
    u = float(row.get("unique_user_growth", 0.0))
    s = float(row.get("share_ratio", 0.0))
    p = float(row.get("cross_platform_presence", 0.0))
    z = float(row.get("z_score", 0.0))
    c = float(row.get("source_concentration", 1.0))

    if g > 0.10:
        messages.append(f"Mentions are growing at {g:+.0%} per window, so attention is expanding rather than staying flat.")
    if a > 0.08:
        messages.append(f"Growth acceleration is positive ({a:+.2f}), which means the rate of growth is itself increasing.")
    if s >= 0.08:
        messages.append(f"Share ratio is {s:.1%}; propagation is being driven by redistribution, not only passive views.")
    if u > 0.08:
        messages.append(f"Unique-user growth is {u:+.0%}, showing that the audience is widening.")
    if p >= 3:
        messages.append(f"The topic is active on {p:.0f} platforms, supporting cross-platform contagion.")
    if z >= 1.5:
        messages.append(f"Current volume is {z:.1f}σ above its own recent baseline, so the activity is statistically unusual.")
    if c >= 0.70:
        messages.append(f"However, {c:.0%} of current activity is concentrated in one source, which increases false-hype risk.")
    if alert.false_hype_risk >= 55:
        messages.append(f"False-hype risk is {alert.false_hype_risk:.0f}/100; the system therefore avoids a full viral alert until the spread becomes more diverse and persistent.")

    if impacts is not None and not impacts.empty:
        top = impacts.iloc[0]
        name = FRIENDLY.get(str(top["feature"]), str(top["feature"]).replace("_", " ").title())
        direction = "up" if float(top["impact"]) >= 0 else "down"
        messages.append(f"Local model explanation: {name} is currently the strongest modeled factor pushing the breakout probability {direction}.")

    if not messages:
        messages.append("No single signal dominates; the decision is based on the combined multi-signal pattern and model ensemble.")
    return messages[:7]
