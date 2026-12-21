import joblib
import pandas as pd

from src.alerting import decide_alert
from src.backtesting import run_backtest
from src.config import MODEL_BUNDLE_PATH
from src.data import aggregate_windows, load_demo, normalize_input
from src.feature_engineering import engineer_features
from src.modeling import predict_bundle_detailed
from src.platform_spread import platform_spread_report
from src.recommendations import recommend_actions


def _demo_features():
    raw = load_demo()
    normalized, _ = normalize_input(raw)
    features = engineer_features(aggregate_windows(normalized, "1h"))
    return normalized, features


def test_genuine_breakout_alerts_before_false_hype():
    normalized, features = _demo_features()
    bundle = joblib.load(MODEL_BUNDLE_PATH)

    genuine = features[features["topic_id"] == "T-001"].reset_index(drop=True).iloc[54]
    gp, gg, ga, _ = predict_bundle_detailed(bundle, genuine)
    gd = decide_alert(genuine, gp, gg, bundle.reliability, ga)
    assert gd.level == "high"
    assert gd.confidence >= 0.55
    assert gd.breakout_eta_hours in {1, 3, 6, 12, 24}
    assert gd.authenticity_label == "Likely organic / contagious"

    hype = features[features["topic_id"] == "T-004"].reset_index(drop=True).iloc[95]
    hp, hg, ha, _ = predict_bundle_detailed(bundle, hype)
    hd = decide_alert(hype, hp, hg, bundle.reliability, ha)
    assert hd.level != "high"
    assert hd.false_hype_risk > gd.false_hype_risk
    assert hd.authenticity_label in {"Mixed signal — verify", "Likely short-lived / narrow hype"}


def test_platform_spread_and_actions_are_available():
    normalized, features = _demo_features()
    report = platform_spread_report(normalized, "T-001")
    assert report.origin_platform
    assert len(report.spread_path) >= 3
    assert 0 <= report.normalized_entropy <= 1

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    row = features[features["topic_id"] == "T-001"].reset_index(drop=True).iloc[54]
    p, g, a, _ = predict_bundle_detailed(bundle, row)
    d = decide_alert(row, p, g, bundle.reliability, a)
    actions = recommend_actions(row, d, report)
    assert len(actions) >= 3
    assert any("content" in x.action.lower() or "campaign" in x.action.lower() for x in actions)


def test_backtest_reports_lead_time_and_short_spike_suppression():
    _, features = _demo_features()
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    result = run_backtest(features, bundle)
    assert result.breakout_topics >= 4
    assert result.early_watch_hits >= 3
    assert result.median_watch_lead_hours is not None
    assert 0 <= result.median_watch_lead_hours <= 24
    assert result.short_lived_spikes >= 2
    assert result.suppressed_short_spikes >= 1


def test_lifecycle_vocabulary_is_exact():
    _, features = _demo_features()
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    allowed = {"Emerging", "Igniting", "Exploding", "Sustaining", "Cooling", "Dead"}
    for _, row in features.groupby("topic_id").tail(1).iterrows():
        p, g, a, _ = predict_bundle_detailed(bundle, row)
        d = decide_alert(row, p, g, bundle.reliability, a)
        assert d.lifecycle in allowed
