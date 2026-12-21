import joblib

from src.config import MODEL_BUNDLE_PATH
from src.data import aggregate_windows, load_demo, normalize_input
from src.feature_engineering import engineer_features
from src.modeling import predict_bundle


def test_bundled_model_predicts_all_horizons():
    raw = load_demo()
    normalized, _ = normalize_input(raw)
    features = engineer_features(aggregate_windows(normalized, "1h"))
    row = features.sort_values("timestamp").groupby("topic_id").tail(1).iloc[0]
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    probabilities, growth = predict_bundle(bundle, row)
    assert set(probabilities) == {1, 3, 6, 12, 24}
    assert set(growth) == {1, 3, 6, 12, 24}
    assert all(0 <= p <= 1 for p in probabilities.values())
