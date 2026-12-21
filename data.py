from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import BASE_METRIC_COLUMNS, COLUMN_ALIASES, DEMO_DATA_PATH
from .topic_clustering import assign_topics


@dataclass(frozen=True)
class DataQualityReport:
    rows_received: int
    rows_valid: int
    topics: int
    platforms: int
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    inferred_unique_users: bool
    inferred_mentions: bool
    warnings: tuple[str, ...]


def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lower_map = {str(c).strip().lower(): c for c in out.columns}
    rename: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in out.columns:
            continue
        for alias in aliases:
            if alias.lower() in lower_map:
                rename[lower_map[alias.lower()]] = canonical
                break
    return out.rename(columns=rename)


def _sentiment_to_score(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    text_map = {
        "positive": 1.0,
        "pos": 1.0,
        "neutral": 0.0,
        "neu": 0.0,
        "negative": -1.0,
        "neg": -1.0,
    }
    mapped = series.astype(str).str.strip().str.lower().map(text_map)
    return numeric.fillna(mapped).fillna(0.0).clip(-1.0, 1.0)


def normalize_input(df: pd.DataFrame, n_clusters: int | None = None) -> tuple[pd.DataFrame, DataQualityReport]:
    if df.empty:
        raise ValueError("The input dataset is empty.")

    rows_received = len(df)
    out = _canonicalize_columns(df)
    warnings: list[str] = []

    if "timestamp" not in out.columns:
        raise ValueError("Missing timestamp column. Accepted aliases include Timestamp, time, datetime, date, created_at.")
    if "platform" not in out.columns:
        out["platform"] = "Unknown"
        warnings.append("No platform/source column was found; all rows were assigned to 'Unknown'.")

    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).dt.tz_convert(None)
    out = out[out["timestamp"].notna()].copy()
    if out.empty:
        raise ValueError("No valid timestamps were found in the input data.")

    inferred_mentions = False
    if "mentions" not in out.columns:
        if "posts" in out.columns:
            out["mentions"] = pd.to_numeric(out["posts"], errors="coerce").fillna(0)
        else:
            out["mentions"] = 1
        inferred_mentions = True
        warnings.append("mentions was missing and was inferred from posts (or one event per row).")

    if "posts" not in out.columns:
        out["posts"] = 1

    inferred_unique_users = False
    if "unique_users" not in out.columns:
        # Conservative demo fallback: do not claim identity information that is not present.
        out["unique_users"] = np.maximum(1, np.minimum(pd.to_numeric(out["mentions"], errors="coerce").fillna(1), pd.to_numeric(out["posts"], errors="coerce").fillna(1)))
        inferred_unique_users = True
        warnings.append("unique_users was missing; a conservative proxy was used. Supply real unique-user counts for production analysis.")

    for col in BASE_METRIC_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    if "sentiment" not in out.columns:
        out["sentiment"] = 0.0
    out["sentiment"] = _sentiment_to_score(out["sentiment"])
    out["platform"] = out["platform"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    out = assign_topics(out, n_clusters=n_clusters)
    out["topic_label"] = out.get("topic_label", out["topic_id"]).fillna(out["topic_id"]).astype(str)

    report = DataQualityReport(
        rows_received=rows_received,
        rows_valid=len(out),
        topics=int(out["topic_id"].nunique()),
        platforms=int(out["platform"].nunique()),
        start_time=out["timestamp"].min(),
        end_time=out["timestamp"].max(),
        inferred_unique_users=inferred_unique_users,
        inferred_mentions=inferred_mentions,
        warnings=tuple(warnings),
    )
    return out.reset_index(drop=True), report


def aggregate_windows(df: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Aggregate event/platform rows into one time-series row per topic and time window."""
    work = df.copy()
    work["window"] = work["timestamp"].dt.floor(freq)
    numeric_sum = ["mentions", "posts", "likes", "comments", "shares", "views"]

    # Aggregate each platform first so we can detect cross-platform expansion.
    platform_agg = (
        work.groupby(["topic_id", "topic_label", "window", "platform"], as_index=False)
        .agg(
            **{c: (c, "sum") for c in numeric_sum},
            unique_users=("unique_users", "sum"),
            sentiment=("sentiment", "mean"),
        )
        .sort_values(["topic_id", "platform", "window"])
    )
    platform_agg["platform_mentions_growth"] = (
        platform_agg.groupby(["topic_id", "platform"])["mentions"]
        .pct_change(fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    platform_agg["platform_active"] = (platform_agg["mentions"] >= 2.0).astype(int)
    platform_agg["platform_growing"] = ((platform_agg["platform_mentions_growth"] > 0.10) & (platform_agg["platform_active"] == 1)).astype(int)

    # Platform diversity helps distinguish contagious spread from a narrow single-source spike.
    platform_agg["window_mentions_total"] = platform_agg.groupby(["topic_id", "window"])["mentions"].transform("sum")
    platform_agg["platform_share"] = platform_agg["mentions"] / platform_agg["window_mentions_total"].clip(lower=1.0)
    platform_agg["entropy_term"] = -platform_agg["platform_share"] * np.log(platform_agg["platform_share"].clip(lower=1e-12))

    grouped = (
        platform_agg.groupby(["topic_id", "topic_label", "window"], as_index=False)
        .agg(
            mentions=("mentions", "sum"),
            posts=("posts", "sum"),
            likes=("likes", "sum"),
            comments=("comments", "sum"),
            shares=("shares", "sum"),
            views=("views", "sum"),
            unique_users=("unique_users", "sum"),
            sentiment=("sentiment", "mean"),
            cross_platform_presence=("platform_active", "sum"),
            platform_growth_count=("platform_growing", "sum"),
            source_concentration=("platform_share", "max"),
            platform_entropy_raw=("entropy_term", "sum"),
        )
        .rename(columns={"window": "timestamp"})
        .sort_values(["topic_id", "timestamp"])
        .reset_index(drop=True)
    )
    denom = np.log(grouped["cross_platform_presence"].clip(lower=2.0))
    grouped["platform_entropy"] = np.where(
        grouped["cross_platform_presence"] > 1,
        grouped["platform_entropy_raw"] / denom,
        0.0,
    )
    grouped["platform_entropy"] = pd.to_numeric(grouped["platform_entropy"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    grouped = grouped.drop(columns=["platform_entropy_raw"])

    # Fill silent windows so horizon shifts really mean 1/3/6/12/24 time windows rather than
    # the next N observed rows. This is essential for leakage-safe temporal forecasting.
    filled_groups: list[pd.DataFrame] = []
    zero_cols = [
        "mentions", "posts", "likes", "comments", "shares", "views", "unique_users",
        "cross_platform_presence", "platform_growth_count", "platform_entropy",
    ]
    for topic_id, topic in grouped.groupby("topic_id", sort=False):
        topic = topic.sort_values("timestamp").set_index("timestamp")
        full_index = pd.date_range(topic.index.min(), topic.index.max(), freq=freq)
        label = str(topic["topic_label"].dropna().iloc[0]) if topic["topic_label"].notna().any() else str(topic_id)
        topic = topic.reindex(full_index)
        topic.index.name = "timestamp"
        topic["topic_id"] = str(topic_id)
        topic["topic_label"] = label
        for col in zero_cols:
            topic[col] = pd.to_numeric(topic[col], errors="coerce").fillna(0.0)
        topic["source_concentration"] = pd.to_numeric(topic.get("source_concentration"), errors="coerce").fillna(1.0).clip(0.0, 1.0)
        topic["sentiment"] = pd.to_numeric(topic["sentiment"], errors="coerce").ffill().fillna(0.0)
        filled_groups.append(topic.reset_index())

    return pd.concat(filled_groups, ignore_index=True).sort_values(["topic_id", "timestamp"]).reset_index(drop=True)


def load_demo() -> pd.DataFrame:
    path = Path(DEMO_DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Demo dataset not found: {path}")
    return pd.read_csv(path)


def expected_schema() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": "2026-08-19 10:00:00",
                "topic_id": "T-001",
                "topic_text": "optional raw text or keywords",
                "platform": "ExampleNetwork",
                "mentions": 120,
                "posts": 74,
                "likes": 2100,
                "comments": 230,
                "shares": 410,
                "views": 18000,
                "unique_users": 96,
                "sentiment": 0.35,
            }
        ]
    )
