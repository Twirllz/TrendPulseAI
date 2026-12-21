from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS


def add_future_targets(features: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Create leakage-safe training targets from future behavior.

    A positive target means the topic shows a strong future expansion relative to its current state.
    The label is intentionally based on future mentions + future momentum, never current platform identity.
    """
    df = features.copy().sort_values(["topic_id", "timestamp"]).reset_index(drop=True)
    grouped = df.groupby("topic_id", group_keys=False)

    for h in horizons:
        future_mentions = grouped["mentions"].shift(-h)
        future_momentum = grouped["momentum_score"].shift(-h)
        growth = (future_mentions - df["mentions"]) / df["mentions"].clip(lower=1.0)
        growth = growth.replace([np.inf, -np.inf], np.nan)
        df[f"future_growth_{h}h"] = growth

        # A breakout can be fast growth, or strong sustained momentum with meaningful growth.
        fast = growth >= (0.45 + 0.035 * min(h, 12))
        sustained = (growth >= 0.20) & (future_momentum >= 72)
        df[f"viral_target_{h}h"] = (fast | sustained).astype(float)
        df.loc[future_mentions.isna(), f"viral_target_{h}h"] = np.nan

    return df
