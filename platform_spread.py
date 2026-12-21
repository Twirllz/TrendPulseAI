from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PlatformSpreadReport:
    origin_platform: str
    spread_path: tuple[str, ...]
    platform_table: pd.DataFrame
    edges: pd.DataFrame
    current_concentration: float
    normalized_entropy: float


def _first_breakout_time(series: pd.DataFrame) -> pd.Timestamp:
    g = series.sort_values("timestamp").copy()
    values = g["mentions"].astype(float)
    baseline = values.shift(1).rolling(8, min_periods=3).median()
    growth = values.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    threshold = np.maximum(3.0, baseline.fillna(values.expanding().median()) * 1.55)
    mask = (values >= threshold) & (growth >= 0.12)
    if mask.any():
        return pd.Timestamp(g.loc[mask, "timestamp"].iloc[0])
    positive = g[values > 0]
    return pd.Timestamp(positive["timestamp"].iloc[0]) if not positive.empty else pd.Timestamp(g["timestamp"].iloc[0])


def platform_spread_report(
    normalized: pd.DataFrame,
    topic_id: str,
    cutoff: pd.Timestamp | None = None,
    freq: str = "1h",
) -> PlatformSpreadReport:
    work = normalized[normalized["topic_id"].astype(str) == str(topic_id)].copy()
    if cutoff is not None:
        work = work[pd.to_datetime(work["timestamp"]) <= pd.Timestamp(cutoff)]
    if work.empty:
        empty = pd.DataFrame(columns=["platform", "breakout_time", "lag_hours", "total_mentions", "current_mentions", "share"])
        return PlatformSpreadReport("Unknown", tuple(), empty, pd.DataFrame(columns=["source", "target", "lag_hours"]), 1.0, 0.0)

    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.floor(freq)
    agg = (
        work.groupby(["platform", "timestamp"], as_index=False)["mentions"].sum()
        .sort_values(["platform", "timestamp"])
    )
    records: list[dict] = []
    latest_time = agg["timestamp"].max()
    for platform, g in agg.groupby("platform", sort=False):
        bt = _first_breakout_time(g)
        current = float(g.loc[g["timestamp"] == latest_time, "mentions"].sum())
        records.append({
            "platform": str(platform),
            "breakout_time": bt,
            "total_mentions": float(g["mentions"].sum()),
            "current_mentions": current,
            "peak_mentions": float(g["mentions"].max()),
        })

    table = pd.DataFrame(records)
    meaningful_threshold = max(5.0, 0.03 * float(table["total_mentions"].sum()))
    meaningful = table[table["total_mentions"] >= meaningful_threshold].copy()
    if not meaningful.empty:
        table = meaningful
    table = table.sort_values(["breakout_time", "total_mentions"], ascending=[True, False]).reset_index(drop=True)
    origin_time = table["breakout_time"].min()
    table["lag_hours"] = (table["breakout_time"] - origin_time).dt.total_seconds().div(3600).round(1)
    current_total = max(float(table["current_mentions"].sum()), 1.0)
    table["share"] = table["current_mentions"] / current_total
    concentration = float(table["share"].max()) if not table.empty else 1.0
    p = table.loc[table["share"] > 0, "share"].to_numpy(dtype=float)
    if len(p) > 1:
        entropy = float(-(p * np.log(p)).sum() / np.log(len(p)))
    else:
        entropy = 0.0

    edges = []
    path = table["platform"].tolist()
    for i in range(len(path) - 1):
        edges.append({
            "source": path[i],
            "target": path[i + 1],
            "lag_hours": float(table.loc[i + 1, "lag_hours"] - table.loc[i, "lag_hours"]),
        })
    return PlatformSpreadReport(
        origin_platform=path[0] if path else "Unknown",
        spread_path=tuple(path),
        platform_table=table,
        edges=pd.DataFrame(edges),
        current_concentration=concentration,
        normalized_entropy=entropy,
    )
