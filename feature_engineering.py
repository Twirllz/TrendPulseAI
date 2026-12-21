from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROLLING_WINDOW
from .utils import clip_finite, sigmoid


def _pct_change(group: pd.Series) -> pd.Series:
    return group.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def engineer_features(windowed: pd.DataFrame, rolling_window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """Create early-virality features using only information available at or before time t."""
    required = {
        "topic_id", "topic_label", "timestamp", "mentions", "posts", "likes", "comments",
        "shares", "views", "unique_users", "sentiment", "cross_platform_presence", "platform_growth_count",
    }
    missing = required.difference(windowed.columns)
    if missing:
        raise ValueError(f"Missing aggregated columns: {sorted(missing)}")

    df = windowed.copy().sort_values(["topic_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("topic_id", group_keys=False)

    total_engagement = df["likes"] + df["comments"] + df["shares"]
    df["engagement"] = total_engagement
    df["engagement_rate"] = total_engagement / df["posts"].clip(lower=1.0)
    df["share_ratio"] = df["shares"] / total_engagement.clip(lower=1.0)

    df["mention_growth_rate"] = g["mentions"].transform(_pct_change)
    df["unique_user_growth"] = g["unique_users"].transform(_pct_change)
    df["engagement_velocity"] = g["engagement"].transform(_pct_change)
    df["share_velocity"] = g["shares"].transform(_pct_change)
    df["sentiment_change"] = g["sentiment"].diff().fillna(0.0)
    if "platform_entropy" not in df.columns:
        df["platform_entropy"] = 0.0
    if "source_concentration" not in df.columns:
        df["source_concentration"] = 1.0
    df["platform_spread_growth"] = g["cross_platform_presence"].diff().fillna(0.0)

    df["acceleration"] = g["mention_growth_rate"].diff().fillna(0.0)
    df["mention_acceleration"] = df["acceleration"]
    df["engagement_acceleration"] = g["engagement_velocity"].diff().fillna(0.0)

    first_seen = g["timestamp"].transform("min")
    df["topic_age"] = (df["timestamp"] - first_seen).dt.total_seconds().div(3600.0).clip(lower=0.0)

    # Historical baseline is shifted by one window to avoid using the current point as its own baseline.
    df["rolling_mean"] = g["mentions"].transform(
        lambda s: s.shift(1).rolling(rolling_window, min_periods=2).mean()
    )
    df["rolling_std"] = g["mentions"].transform(
        lambda s: s.shift(1).rolling(rolling_window, min_periods=2).std(ddof=0)
    )
    fallback_mean = g["mentions"].transform(lambda s: s.expanding(min_periods=1).mean().shift(1))
    df["rolling_mean"] = df["rolling_mean"].fillna(fallback_mean).fillna(df["mentions"])
    df["rolling_std"] = df["rolling_std"].fillna(0.0)
    df["z_score"] = (df["mentions"] - df["rolling_mean"]) / df["rolling_std"].replace(0, np.nan)
    df["z_score"] = df["z_score"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    prev_users = g["unique_users"].shift(1).fillna(df["unique_users"])
    new_users = (df["unique_users"] - prev_users).clip(lower=0.0)
    df["new_user_ratio"] = new_users / df["unique_users"].clip(lower=1.0)

    positive_growth = (df["mention_growth_rate"] > 0.05).astype(float)
    df["trend_consistency"] = (
        positive_growth.groupby(df["topic_id"])
        .transform(lambda s: s.rolling(4, min_periods=1).mean())
    )

    # Abnormality combines volume anomaly, engagement acceleration and share velocity.
    anomaly_raw = (
        0.55 * df["z_score"].clip(-5, 5)
        + 0.25 * df["engagement_acceleration"].clip(-3, 3)
        + 0.20 * df["share_velocity"].clip(-3, 5)
    )
    df["abnormal_activity_score"] = 100.0 * sigmoid(anomaly_raw)

    # Explainable composite used as a product-facing "trend intensity" signal.
    momentum_raw = (
        1.45 * df["mention_growth_rate"].clip(-1, 4)
        + 1.20 * df["acceleration"].clip(-2, 3)
        + 1.00 * df["unique_user_growth"].clip(-1, 3)
        + 0.85 * df["share_velocity"].clip(-1, 5)
        + 0.55 * df["z_score"].clip(-4, 5)
        + 0.50 * df["trend_consistency"]
        + 0.24 * np.log1p(df["cross_platform_presence"].clip(lower=0))
        + 0.20 * df["platform_entropy"].clip(0, 1)
        + 0.18 * df["platform_spread_growth"].clip(-2, 4)
        - 0.20 * df["source_concentration"].clip(0, 1)
        + 0.18 * df["sentiment_change"].abs().clip(0, 1)
        - 1.20
    )
    df["momentum_score"] = 100.0 * sigmoid(momentum_raw)

    bounded = {
        "mention_growth_rate": (-1.0, 8.0),
        "unique_user_growth": (-1.0, 8.0),
        "engagement_velocity": (-1.0, 10.0),
        "share_velocity": (-1.0, 12.0),
        "acceleration": (-8.0, 8.0),
        "mention_acceleration": (-8.0, 8.0),
        "engagement_acceleration": (-10.0, 10.0),
        "sentiment_change": (-2.0, 2.0),
        "z_score": (-8.0, 12.0),
        "platform_spread_growth": (-5.0, 5.0),
        "platform_entropy": (0.0, 1.0),
        "source_concentration": (0.0, 1.0),
        "new_user_ratio": (0.0, 1.0),
        "trend_consistency": (0.0, 1.0),
        "abnormal_activity_score": (0.0, 100.0),
        "momentum_score": (0.0, 100.0),
    }
    for col, (lo, hi) in bounded.items():
        df[col] = clip_finite(df[col], lo, hi)

    return df
