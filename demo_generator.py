from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DemoTopic:
    topic_id: str
    label: str
    keywords: str
    pattern: str
    base: float
    onset: int
    strength: float
    sentiment_base: float


TOPICS = [
    DemoTopic("T-001", "AI Agent Breakthrough", "ai agents autonomous workflow tools", "viral", 16, 54, 6.5, 0.34),
    DemoTopic("T-002", "Indie Game Surprise", "indie game launch speedrun community", "viral", 12, 78, 5.2, 0.48),
    DemoTopic("T-003", "Battery Research", "solid state battery research energy", "slow_burn", 18, 38, 2.9, 0.26),
    DemoTopic("T-004", "Celebrity Rumor", "celebrity rumor leaked story", "false_hype", 14, 96, 9.0, -0.12),
    DemoTopic("T-005", "Creator Economy Update", "creator economy platform monetization", "emerging", 11, 112, 3.4, 0.16),
    DemoTopic("T-006", "Travel Hack", "travel hack cheap flights itinerary", "stable", 22, 40, 1.4, 0.44),
    DemoTopic("T-007", "Open Source Model", "open source model release benchmark", "viral", 13, 132, 5.9, 0.31),
    DemoTopic("T-008", "Fitness Challenge", "fitness challenge workout social", "cooling", 28, 20, 3.5, 0.52),
    DemoTopic("T-009", "Privacy Policy Debate", "privacy policy data rights debate", "emerging", 10, 145, 3.2, -0.08),
    DemoTopic("T-010", "Food Microtrend", "recipe food trend viral kitchen", "false_hype", 15, 150, 7.4, 0.39),
]

PLATFORMS = {
    "ShortVideo": (1.25, 1.30),
    "VideoHub": (0.85, 1.45),
    "Microblog": (1.15, 0.95),
    "PhotoSocial": (1.05, 1.15),
    "ForumNet": (0.72, 0.70),
}


def _activity(topic: DemoTopic, t: int) -> float:
    x = t - topic.onset
    if topic.pattern == "viral":
        logistic = 1.0 / (1.0 + np.exp(-x / 7.0))
        return topic.base * (1.0 + topic.strength * logistic)
    if topic.pattern == "slow_burn":
        return topic.base * (1.0 + topic.strength * max(x, 0) / 190.0)
    if topic.pattern == "emerging":
        logistic = 1.0 / (1.0 + np.exp(-x / 12.0))
        return topic.base * (1.0 + topic.strength * 0.75 * logistic)
    if topic.pattern == "false_hype":
        spike = np.exp(-0.5 * (x / 3.2) ** 2)
        return topic.base * (1.0 + topic.strength * spike)
    if topic.pattern == "cooling":
        return topic.base * (1.0 + topic.strength * np.exp(-max(t, 0) / 38.0))
    return topic.base * (1.0 + 0.12 * np.sin(t / 10.0))


def generate_demo(path: str | Path, hours: int = 192, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-06-01 00:00:00")
    rows: list[dict] = []

    for topic in TOPICS:
        for t in range(hours):
            global_activity = _activity(topic, t)
            circadian = 0.78 + 0.28 * (1 + np.sin((t % 24 - 7) / 24 * 2 * np.pi))
            for platform_idx, (platform, (reach_factor, engagement_factor)) in enumerate(PLATFORMS.items()):
                # Cross-platform spread appears later for genuine viral patterns. False hype stays narrow.
                if topic.pattern == "false_hype" and platform_idx >= 2:
                    active_factor = 0.008
                elif topic.pattern in {"viral", "emerging"}:
                    activation = 1 / (1 + np.exp(-(t - topic.onset - platform_idx * 5) / 6.0))
                    active_factor = 0.40 + 0.60 * activation
                else:
                    active_factor = 0.68 + 0.08 * platform_idx

                lam = max(0.3, global_activity * reach_factor * circadian * active_factor)
                mentions = int(rng.poisson(lam))
                posts = int(max(1, rng.poisson(max(0.5, mentions * 0.55))))

                if topic.pattern == "false_hype":
                    share_prop = 0.035 + rng.normal(0, 0.006)
                    user_prop = 0.38 + rng.normal(0, 0.04)
                elif topic.pattern == "viral":
                    stage = 1 / (1 + np.exp(-(t - topic.onset) / 8.0))
                    share_prop = 0.09 + 0.12 * stage + rng.normal(0, 0.008)
                    user_prop = 0.58 + 0.22 * stage + rng.normal(0, 0.035)
                else:
                    share_prop = 0.07 + rng.normal(0, 0.008)
                    user_prop = 0.55 + rng.normal(0, 0.04)

                unique_users = int(max(1, min(mentions, round(mentions * np.clip(user_prop, 0.25, 0.92)))))
                likes = int(max(0, rng.poisson(max(1, posts * 18 * engagement_factor))))
                comments = int(max(0, rng.poisson(max(1, posts * 2.8 * engagement_factor))))
                shares = int(max(0, rng.poisson(max(0.3, (likes + comments) * np.clip(share_prop, 0.015, 0.35)))))
                views = int(max(mentions, rng.poisson(max(10, mentions * 85 * reach_factor))))

                sentiment_shift = 0.0
                if topic.pattern == "viral":
                    sentiment_shift = 0.18 / (1 + np.exp(-(t - topic.onset) / 6.0))
                if topic.pattern == "false_hype":
                    sentiment_shift = -0.20 * np.exp(-0.5 * ((t - topic.onset) / 4.0) ** 2)
                sentiment = float(np.clip(topic.sentiment_base + sentiment_shift + rng.normal(0, 0.08), -1, 1))

                rows.append(
                    {
                        "timestamp": start + pd.Timedelta(hours=t),
                        "topic_id": topic.topic_id,
                        "topic_text": topic.keywords,
                        "topic_label": topic.label,
                        "platform": platform,
                        "mentions": mentions,
                        "posts": posts,
                        "likes": likes,
                        "comments": comments,
                        "shares": shares,
                        "views": views,
                        "unique_users": unique_users,
                        "sentiment": round(sentiment, 4),
                        "demo_pattern": topic.pattern,
                    }
                )

    df = pd.DataFrame(rows).sort_values(["timestamp", "topic_id", "platform"]).reset_index(drop=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
