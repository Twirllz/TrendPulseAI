from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DEMO_DATA_PATH = DATA_DIR / "demo" / "demo_temporal_topics.csv"
SOURCE_DATA_PATH = DATA_DIR / "source" / "social_media_engagement_dataset.csv"
MODEL_BUNDLE_PATH = MODELS_DIR / "viral_temporal_bundle.joblib"
DEEP_MODEL_PATH = MODELS_DIR / "gru_temporal.pt"
METRICS_PATH = MODELS_DIR / "metrics.json"

APP_NAME = "TrendPulse AI"
APP_VERSION = "4.0"
HORIZONS = (1, 3, 6, 12, 24)
PRIMARY_HORIZON = 6
ROLLING_WINDOW = 6
SEQUENCE_LENGTH = 12
RANDOM_STATE = 42

BASE_METRIC_COLUMNS = (
    "mentions", "posts", "likes", "comments", "shares", "views", "unique_users",
)

MODEL_FEATURES = [
    "mentions",
    "posts",
    "likes",
    "comments",
    "shares",
    "views",
    "unique_users",
    "mention_growth_rate",
    "engagement_rate",
    "share_ratio",
    "acceleration",
    "unique_user_growth",
    "sentiment_change",
    "cross_platform_presence",
    "topic_age",
    "rolling_mean",
    "rolling_std",
    "z_score",
    "engagement_velocity",
    "share_velocity",
    "mention_acceleration",
    "engagement_acceleration",
    "new_user_ratio",
    "abnormal_activity_score",
    "platform_growth_count",
    "platform_spread_growth",
    "platform_entropy",
    "source_concentration",
    "trend_consistency",
    "momentum_score",
]

DEEP_FEATURES = [
    "mention_growth_rate",
    "engagement_rate",
    "share_ratio",
    "acceleration",
    "unique_user_growth",
    "sentiment_change",
    "cross_platform_presence",
    "platform_spread_growth",
    "platform_entropy",
    "source_concentration",
    "z_score",
    "engagement_velocity",
    "trend_consistency",
    "momentum_score",
]

COLUMN_ALIASES = {
    "timestamp": {"timestamp", "time", "datetime", "date", "created_at", "published_at"},
    "topic_id": {"topic_id", "topic", "cluster", "cluster_id", "category"},
    "topic_text": {"topic_text", "text", "content", "caption", "keywords", "keyword"},
    "platform": {"platform", "source", "network", "channel"},
    "mentions": {"mentions", "mention_count", "mention", "posts_count"},
    "posts": {"posts", "post_count", "content_count"},
    "likes": {"likes", "like_count"},
    "comments": {"comments", "comment_count", "replies"},
    "shares": {"shares", "share_count", "reposts", "retweets"},
    "views": {"views", "view_count", "impressions"},
    "unique_users": {"unique_users", "unique_user_count", "authors", "unique_authors"},
    "sentiment": {"sentiment", "sentiment_score", "polarity"},
}
