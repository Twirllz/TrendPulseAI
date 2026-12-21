from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alerting import AlertDecision, decide_alert
from .modeling import ModelBundle, predict_bundle_detailed


@dataclass(frozen=True)
class SimulationResult:
    row: pd.Series
    probabilities: dict[int, float]
    growth: dict[int, float]
    agreement: float
    decision: AlertDecision


def simulate_scenario(
    row: pd.Series,
    bundle: ModelBundle,
    *,
    velocity_delta_pct: float = 0.0,
    acceleration_delta_pct: float = 0.0,
    engagement_delta_pct: float = 0.0,
    spread_delta_pct: float = 0.0,
    persistence_delta_pct: float = 0.0,
) -> SimulationResult:
    """Apply transparent what-if changes to early-trend signals and re-score them."""
    out = row.copy()

    velocity_factor = max(0.0, 1.0 + velocity_delta_pct / 100.0)
    acceleration_factor = max(0.0, 1.0 + acceleration_delta_pct / 100.0)
    engagement_factor = max(0.0, 1.0 + engagement_delta_pct / 100.0)
    spread_factor = max(0.0, 1.0 + spread_delta_pct / 100.0)
    persistence_factor = max(0.0, 1.0 + persistence_delta_pct / 100.0)

    for col in ["mention_growth_rate", "share_velocity", "engagement_velocity"]:
        out[col] = float(out.get(col, 0.0)) * velocity_factor

    for col in ["acceleration", "mention_acceleration", "engagement_acceleration"]:
        out[col] = float(out.get(col, 0.0)) * acceleration_factor

    out["share_ratio"] = float(np.clip(float(out.get("share_ratio", 0.0)) * engagement_factor, 0, 1))
    out["engagement_rate"] = max(0.0, float(out.get("engagement_rate", 0.0)) * engagement_factor)
    out["unique_user_growth"] = float(out.get("unique_user_growth", 0.0)) * (0.65 * engagement_factor + 0.35 * velocity_factor)

    current_platforms = float(out.get("cross_platform_presence", 1.0))
    added_platform_signal = max(0.0, (spread_factor - 1.0) * 3.0)
    out["cross_platform_presence"] = float(np.clip(current_platforms + added_platform_signal, 1.0, 8.0))
    out["platform_growth_count"] = float(np.clip(float(out.get("platform_growth_count", 0.0)) + added_platform_signal, 0.0, 8.0))
    out["platform_spread_growth"] = float(np.clip(float(out.get("platform_spread_growth", 0.0)) * spread_factor + 0.35 * added_platform_signal, -5.0, 5.0))
    out["platform_entropy"] = float(np.clip(float(out.get("platform_entropy", 0.0)) + 0.16 * max(spread_factor - 1.0, 0.0), 0.0, 1.0))
    out["source_concentration"] = float(np.clip(float(out.get("source_concentration", 1.0)) - 0.20 * max(spread_factor - 1.0, 0.0), 0.0, 1.0))

    out["trend_consistency"] = float(np.clip(float(out.get("trend_consistency", 0.0)) * persistence_factor, 0.0, 1.0))

    # Keep the product-facing momentum consistent with the scenario while leaving the
    # trained model features explicit and inspectable.
    base_momentum = float(row.get("momentum_score", 0.0))
    delta = (
        0.18 * velocity_delta_pct
        + 0.14 * acceleration_delta_pct
        + 0.14 * engagement_delta_pct
        + 0.16 * spread_delta_pct
        + 0.12 * persistence_delta_pct
    )
    out["momentum_score"] = float(np.clip(base_momentum + delta, 0.0, 100.0))

    probabilities, growth, agreement, _ = predict_bundle_detailed(bundle, out)
    decision = decide_alert(out, probabilities, growth, bundle.reliability, agreement)
    return SimulationResult(out, probabilities, growth, agreement, decision)
