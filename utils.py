from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def safe_divide(num, den, fill: float = 0.0):
    """Vectorized safe division for scalars, numpy arrays, or pandas objects."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.asarray(num, dtype=float) / np.asarray(den, dtype=float)
    result = np.where(np.isfinite(result), result, fill)
    if np.ndim(result) == 0:
        return float(result)
    return result


def clip_finite(series: pd.Series, lower: float, upper: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return values.clip(lower, upper)


def sigmoid(x):
    x = np.clip(np.asarray(x, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def minmax_percent(value: float, low: float, high: float) -> float:
    if high <= low:
        return 50.0
    return float(np.clip((value - low) / (high - low), 0, 1) * 100)


def robust_percentile(series: pd.Series, value: float) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    if clean.size == 0:
        return 50.0
    return float(100.0 * np.mean(clean <= value))


def geometric_confidence(probabilities: Iterable[float]) -> float:
    vals = [float(np.clip(v, 1e-6, 1.0)) for v in probabilities]
    if not vals:
        return 0.0
    return float(math.exp(sum(math.log(v) for v in vals) / len(vals)))
