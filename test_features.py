from src.data import aggregate_windows, normalize_input
from src.demo_generator import generate_demo
from src.feature_engineering import engineer_features


def test_early_virality_features_are_finite(tmp_path):
    raw = generate_demo(tmp_path / "demo.csv", hours=72)
    normalized, _ = normalize_input(raw)
    features = engineer_features(aggregate_windows(normalized, "1h"))
    required = [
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
        "momentum_score",
    ]
    assert all(c in features.columns for c in required)
    assert features[required].notna().all().all()
    assert features["momentum_score"].between(0, 100).all()


def test_topic_age_never_goes_backwards(tmp_path):
    raw = generate_demo(tmp_path / "demo.csv", hours=48)
    normalized, _ = normalize_input(raw)
    features = engineer_features(aggregate_windows(normalized, "1h"))
    for _, group in features.groupby("topic_id"):
        assert (group["topic_age"].diff().dropna() >= 0).all()
