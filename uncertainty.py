from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProbabilityBand:
    horizon: int
    probability: float
    low: float
    high: float


def agreement_label(agreement: float) -> str:
    agreement = float(np.clip(agreement, 0, 1))
    if agreement >= 0.84:
        return "HIGH"
    if agreement >= 0.66:
        return "MEDIUM"
    return "LOW"


def confidence_label(confidence: float) -> str:
    confidence = float(np.clip(confidence, 0, 1))
    if confidence >= 0.82:
        return "HIGH"
    if confidence >= 0.64:
        return "MEDIUM"
    return "LOW"


def member_probability_bands(
    probabilities: dict[int, float],
    member_probabilities: dict[int, dict[str, float]],
    deep_probability: float | None = None,
) -> list[ProbabilityBand]:
    """Build honest uncertainty bands from disagreement between model members.

    This is a *model range*, not a formal statistical confidence interval. The 6h
    range also includes the GRU signal when available.
    """
    bands: list[ProbabilityBand] = []
    for horizon, p in sorted(probabilities.items()):
        values = list(member_probabilities.get(horizon, {}).values())
        if horizon == 6 and deep_probability is not None:
            values.append(float(deep_probability))
        if values:
            low = min(min(values), float(p))
            high = max(max(values), float(p))
            # Avoid a visually misleading zero-width band when models match exactly.
            floor = 0.025
            low = min(low, float(p) - floor)
            high = max(high, float(p) + floor)
        else:
            low, high = float(p) - 0.06, float(p) + 0.06
        bands.append(ProbabilityBand(int(horizon), float(p), float(np.clip(low, 0, 1)), float(np.clip(high, 0, 1))))
    return bands
