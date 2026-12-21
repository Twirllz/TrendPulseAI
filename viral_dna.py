from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _score(value: float, center: float, scale: float) -> float:
    """Smoothly map an arbitrary signal to 0..100."""
    z = (float(value) - center) / max(scale, 1e-9)
    return float(100.0 / (1.0 + np.exp(-z)))


def _clip100(value: float) -> float:
    return float(np.clip(value, 0.0, 100.0))


@dataclass(frozen=True)
class ViralDNA:
    velocity: float
    acceleration: float
    engagement: float
    spread: float
    persistence: float
    audience: float

    def as_dict(self) -> dict[str, float]:
        return {
            "Velocity": self.velocity,
            "Acceleration": self.acceleration,
            "Engagement": self.engagement,
            "Spread": self.spread,
            "Persistence": self.persistence,
            "Audience": self.audience,
        }

    @property
    def composite(self) -> float:
        values = np.asarray(list(self.as_dict().values()), dtype=float)
        weights = np.asarray([0.20, 0.18, 0.18, 0.18, 0.15, 0.11], dtype=float)
        return float(np.dot(values, weights) / weights.sum())


def build_viral_dna(row: pd.Series) -> ViralDNA:
    """Build a product-facing fingerprint from leakage-safe early-trend signals.

    The DNA is intentionally interpretable. It is not a second ML model and it does
    not replace the ensemble probability; it summarizes *how* the current trend is
    behaving so users can understand the shape of virality.
    """
    mention_growth = float(row.get("mention_growth_rate", 0.0))
    share_velocity = float(row.get("share_velocity", 0.0))
    engagement_velocity = float(row.get("engagement_velocity", 0.0))
    acceleration = float(row.get("acceleration", 0.0))
    engagement_acceleration = float(row.get("engagement_acceleration", 0.0))
    share_ratio = float(row.get("share_ratio", 0.0))
    engagement_rate = float(row.get("engagement_rate", 0.0))
    platforms = float(row.get("cross_platform_presence", 1.0))
    platform_entropy = float(row.get("platform_entropy", 0.0))
    source_concentration = float(row.get("source_concentration", 1.0))
    consistency = float(row.get("trend_consistency", 0.0))
    user_growth = float(row.get("unique_user_growth", 0.0))
    new_user_ratio = float(row.get("new_user_ratio", 0.0))

    velocity = _clip100(
        0.52 * _score(mention_growth, 0.08, 0.22)
        + 0.28 * _score(share_velocity, 0.05, 0.28)
        + 0.20 * _score(engagement_velocity, 0.04, 0.25)
    )
    accel = _clip100(
        0.66 * _score(acceleration, 0.03, 0.20)
        + 0.34 * _score(engagement_acceleration, 0.02, 0.25)
    )
    engagement = _clip100(
        0.58 * _score(share_ratio, 0.055, 0.055)
        + 0.42 * _score(np.log1p(max(engagement_rate, 0.0)), 2.0, 1.2)
    )
    spread = _clip100(
        0.42 * np.clip((platforms - 1.0) / 4.0, 0.0, 1.0) * 100.0
        + 0.34 * np.clip(platform_entropy, 0.0, 1.0) * 100.0
        + 0.24 * (1.0 - np.clip(source_concentration, 0.0, 1.0)) * 100.0
    )
    persistence = _clip100(
        0.75 * np.clip(consistency, 0.0, 1.0) * 100.0
        + 0.25 * _score(mention_growth, -0.02, 0.18)
    )
    audience = _clip100(
        0.66 * _score(user_growth, 0.04, 0.22)
        + 0.34 * np.clip(new_user_ratio, 0.0, 1.0) * 100.0
    )
    return ViralDNA(velocity, accel, engagement, spread, persistence, audience)


def false_hype_components(row: pd.Series) -> dict[str, float]:
    """Return interpretable 0..100 risk components used to inspect fragile hype."""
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
    return {
        "Spike without contagion": _clip100(100 * spike_without_contagion),
        "Weak sharing": _clip100(100 * (1 - np.clip(share / 0.20, 0, 1))),
        "Weak audience expansion": _clip100(100 * (1 - np.clip((user_growth + 0.05) / 0.75, 0, 1))),
        "Platform narrowness": _clip100(100 * (1 - np.clip((platforms - 1) / 3.0, 0, 1))),
        "Source concentration": _clip100(100 * np.clip((concentration - 0.45) / 0.50, 0, 1)),
        "No new spread": _clip100(100 * (1 - np.clip((spread_growth + 0.25) / 1.25, 0, 1))),
        "Inconsistent growth": _clip100(100 * (1 - np.clip(consistency, 0, 1))),
        "Deceleration": _clip100(100 * np.clip(-acceleration / 1.5, 0, 1)),
    }
