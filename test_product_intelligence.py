import joblib
import pandas as pd

from src.alerting import authenticity_score, lifecycle_stage
from src.config import MODEL_BUNDLE_PATH
from src.data import aggregate_windows, load_demo, normalize_input
from src.feature_engineering import engineer_features
from src.simulation import simulate_scenario
from src.uncertainty import agreement_label, member_probability_bands
from src.viral_dna import build_viral_dna, false_hype_components


def _features():
    raw = load_demo()
    normalized, _ = normalize_input(raw)
    return engineer_features(aggregate_windows(normalized, "1h"))


def test_viral_dna_is_bounded_and_interpretable():
    features = _features()
    row = features[features["topic_id"] == "T-001"].reset_index(drop=True).iloc[54]
    dna = build_viral_dna(row)
    assert set(dna.as_dict()) == {"Velocity", "Acceleration", "Engagement", "Spread", "Persistence", "Audience"}
    assert all(0 <= value <= 100 for value in dna.as_dict().values())
    assert 0 <= dna.composite <= 100


def test_false_hype_components_are_bounded():
    features = _features()
    row = features[features["topic_id"] == "T-004"].reset_index(drop=True).iloc[95]
    parts = false_hype_components(row)
    assert len(parts) >= 6
    assert all(0 <= value <= 100 for value in parts.values())


def test_authenticity_is_inverse_of_risk():
    assert authenticity_score(18) == 82
    assert authenticity_score(120) == 0


def test_dead_lifecycle_exists_for_exhausted_topic():
    row = pd.Series({
        "topic_age": 72,
        "momentum_score": 12,
        "mention_growth_rate": -0.35,
        "acceleration": -0.2,
        "z_score": -0.5,
        "trend_consistency": 0.1,
    })
    assert lifecycle_stage(row, 0.05) == "Dead"


def test_model_range_contains_ensemble_probability():
    bands = member_probability_bands(
        {1: .4, 3: .6, 6: .7},
        {1: {"rf": .35, "xgb": .45}, 3: {"rf": .55, "xgb": .68}, 6: {"rf": .64, "xgb": .76}},
        deep_probability=.72,
    )
    assert all(b.low <= b.probability <= b.high for b in bands)
    assert agreement_label(.9) == "HIGH"
    assert agreement_label(.7) == "MEDIUM"
    assert agreement_label(.4) == "LOW"


def test_what_if_simulator_runs_full_ensemble():
    features = _features()
    row = features[features["topic_id"] == "T-001"].reset_index(drop=True).iloc[54]
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    result = simulate_scenario(
        row,
        bundle,
        velocity_delta_pct=10,
        acceleration_delta_pct=10,
        engagement_delta_pct=20,
        spread_delta_pct=15,
        persistence_delta_pct=10,
    )
    assert set(result.probabilities) == {1, 3, 6, 12, 24}
    assert 0 <= result.probabilities[6] <= 1
    assert 0 <= result.decision.confidence <= 1
