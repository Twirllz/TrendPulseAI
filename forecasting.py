from __future__ import annotations

import numpy as np
import pandas as pd


def make_forecast_frame(
    history: pd.DataFrame,
    growth_forecasts: dict[int, float],
    growth_mae: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Convert horizon growth forecasts into chart-ready future mention estimates."""
    if history.empty:
        return pd.DataFrame(columns=["timestamp", "forecast_mentions", "lower", "upper", "horizon"])

    last = history.sort_values("timestamp").iloc[-1]
    current_mentions = max(float(last["mentions"]), 1.0)
    current_time = pd.Timestamp(last["timestamp"])
    rows = []
    for horizon, growth in sorted(growth_forecasts.items()):
        growth = float(np.clip(growth, -0.95, 20.0))
        prediction = current_mentions * (1.0 + growth)
        error = float((growth_mae or {}).get(horizon, 0.28))
        spread = current_mentions * max(0.15, error) * (1.0 + horizon / 24.0)
        rows.append(
            {
                "timestamp": current_time + pd.Timedelta(hours=horizon),
                "forecast_mentions": max(0.0, prediction),
                "lower": max(0.0, prediction - spread),
                "upper": max(0.0, prediction + spread),
                "horizon": horizon,
            }
        )
    return pd.DataFrame(rows)


def probability_curve(probabilities: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"horizon": f"{h}h", "hours": h, "probability": 100 * p} for h, p in sorted(probabilities.items())]
    )
