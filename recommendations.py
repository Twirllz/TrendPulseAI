from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .alerting import AlertDecision
from .platform_spread import PlatformSpreadReport


@dataclass(frozen=True)
class Recommendation:
    priority: str
    action: str
    rationale: str


@dataclass(frozen=True)
class ActionPlan:
    status: str
    headline: str
    primary_action: str
    priority_platform: str
    opportunity_window: str
    recommendations: tuple[Recommendation, ...]


def recommend_actions(row: pd.Series, alert: AlertDecision, spread: PlatformSpreadReport) -> list[Recommendation]:
    stage = alert.lifecycle
    risk = alert.false_hype_risk
    sentiment = float(row.get("sentiment", 0.0))
    origin = spread.origin_platform
    next_platform = spread.spread_path[1] if len(spread.spread_path) > 1 else None

    if risk >= 60:
        return [
            Recommendation("HIGH", "Verify before amplifying", "The spike is concentrated or fragile; do not treat it as confirmed organic virality yet."),
            Recommendation("MEDIUM", "Monitor user and platform diversity", "Wait for unique-user expansion and cross-platform contagion instead of reacting to raw volume alone."),
            Recommendation("LOW", "Prepare content, keep spend paused", "Draft a response so you can move quickly if the signal becomes persistent, but avoid committing campaign budget yet."),
        ]

    if stage in {"Exploding", "Igniting"}:
        actions = [
            Recommendation("HIGH", "Create and publish trend-relevant content now", f"The trend is {stage.lower()} and the model sees a near-term breakout window."),
            Recommendation("HIGH", "Activate a rapid campaign", "Use the short lead time while share velocity, unique-user growth and momentum are still increasing."),
            Recommendation("MEDIUM", f"Lead on {origin}", "This is the earliest platform in the current diffusion path; tailor the first creative to its native format."),
        ]
        if next_platform:
            actions.append(Recommendation("MEDIUM", f"Bridge into {next_platform}", "The spread map indicates this platform is next in the observed migration path."))
        if sentiment < -0.25:
            actions.append(Recommendation("HIGH", "Use a safety/response angle", "Momentum is strong but sentiment is negative; reactive messaging is safer than celebratory amplification."))
        return actions[:4]

    if stage == "Sustaining":
        return [
            Recommendation("MEDIUM", "Publish differentiated follow-up content", "The trend has durable attention, so novelty matters more than being first."),
            Recommendation("MEDIUM", "Retarget the strongest platform", f"Keep monitoring {origin} and the platforms carrying the largest current share."),
            Recommendation("LOW", "Watch fatigue signals", "If acceleration and share velocity turn negative, transition from acquisition to retention content."),
        ]

    if stage in {"Cooling", "Dead"}:
        return [
            Recommendation("HIGH", "Avoid fresh campaign spend", "The trend is losing momentum and additional spend has a higher opportunity cost."),
            Recommendation("MEDIUM", "Repurpose evergreen material", "Capture residual interest without relying on continued viral growth."),
            Recommendation("LOW", "Monitor for a second wave", "A renewed cross-platform expansion or sentiment shift could create a new ignition phase."),
        ]

    return [
        Recommendation("MEDIUM", "Monitor and prepare", "The topic is emerging but has not yet earned a high-priority response."),
        Recommendation("LOW", "Draft platform-native creative", f"Prepare an asset for {origin} so you can react quickly if acceleration strengthens."),
        Recommendation("LOW", "Wait for stronger sharing evidence", "A rise in shares and unique users would make the signal more actionable."),
    ]


def build_action_plan(row: pd.Series, alert: AlertDecision, spread: PlatformSpreadReport) -> ActionPlan:
    recommendations = tuple(recommend_actions(row, alert, spread))
    priority_platform = spread.origin_platform if spread.origin_platform != "Unknown" else "Highest-signal platform"
    if len(spread.spread_path) > 1 and alert.lifecycle in {"Igniting", "Exploding"}:
        priority_platform = spread.spread_path[1]

    if alert.false_hype_risk >= 60:
        return ActionPlan(
            status="FALSE HYPE RISK",
            headline="Do not invest heavily yet",
            primary_action="Verify the signal before amplification",
            priority_platform=spread.origin_platform,
            opportunity_window="Wait for cross-platform confirmation",
            recommendations=recommendations,
        )
    if alert.level == "high":
        return ActionPlan(
            status="HIGH OPPORTUNITY",
            headline="Move before the breakout becomes obvious",
            primary_action="Create content / activate campaign now",
            priority_platform=priority_platform,
            opportunity_window=alert.breakout_window,
            recommendations=recommendations,
        )
    if alert.level == "watch":
        return ActionPlan(
            status="EARLY OPPORTUNITY",
            headline="Prepare now, commit when confirmation strengthens",
            primary_action="Monitor + prepare platform-native content",
            priority_platform=priority_platform,
            opportunity_window=alert.breakout_window,
            recommendations=recommendations,
        )
    return ActionPlan(
        status="LOW PRIORITY",
        headline="No immediate activation required",
        primary_action="Monitor for acceleration or cross-platform confirmation",
        priority_platform=priority_platform,
        opportunity_window="No confirmed opportunity window",
        recommendations=recommendations,
    )
