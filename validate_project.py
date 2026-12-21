from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerting import authenticity_score, decide_alert
from src.backtesting import run_backtest
from src.config import DEEP_MODEL_PATH, METRICS_PATH, MODEL_BUNDLE_PATH
from src.data import aggregate_windows, load_demo, normalize_input
from src.deep_temporal import load_gru, predict_gru
from src.feature_engineering import engineer_features
from src.modeling import predict_bundle_detailed
from src.platform_spread import platform_spread_report
from src.simulation import simulate_scenario
from src.uncertainty import member_probability_bands
from src.viral_dna import build_viral_dna, false_hype_components


def main() -> None:
    raw = load_demo()
    normalized, report = normalize_input(raw)
    windows = aggregate_windows(normalized, "1h")
    features = engineer_features(windows)
    bundle = joblib.load(MODEL_BUNDLE_PATH)

    assert report.topics == 10
    assert report.platforms == 5
    assert len(features) == 1920

    required = [
        "mention_growth_rate", "engagement_rate", "share_ratio", "acceleration",
        "unique_user_growth", "sentiment_change", "cross_platform_presence",
        "topic_age", "rolling_mean", "rolling_std", "z_score",
        "platform_entropy", "source_concentration", "platform_spread_growth",
        "trend_consistency", "momentum_score",
    ]
    for col in required:
        assert col in features.columns and features[col].notna().all(), col

    genuine = features[features["topic_id"] == "T-001"].reset_index(drop=True).iloc[54]
    gp, gg, ga, gm = predict_bundle_detailed(bundle, genuine)
    gd = decide_alert(genuine, gp, gg, bundle.reliability, ga)
    assert gd.level == "high", gd
    assert gd.breakout_eta_hours is not None
    assert gd.confidence >= 0.55
    assert authenticity_score(gd.false_hype_risk) > 50

    dna = build_viral_dna(genuine)
    assert all(0 <= value <= 100 for value in dna.as_dict().values())
    assert 0 <= dna.composite <= 100
    assert len(false_hype_components(genuine)) >= 6

    bands = member_probability_bands(gp, gm)
    assert all(b.low <= b.probability <= b.high for b in bands)

    scenario = simulate_scenario(
        genuine,
        bundle,
        velocity_delta_pct=10,
        acceleration_delta_pct=10,
        engagement_delta_pct=20,
        spread_delta_pct=15,
        persistence_delta_pct=10,
    )
    assert 0 <= scenario.probabilities[6] <= 1

    hype = features[features["topic_id"] == "T-004"].reset_index(drop=True).iloc[95]
    hp, hg, ha, _ = predict_bundle_detailed(bundle, hype)
    hd = decide_alert(hype, hp, hg, bundle.reliability, ha)
    assert hd.level != "high", hd
    assert hd.false_hype_risk > gd.false_hype_risk

    spread = platform_spread_report(normalized, "T-001")
    assert len(spread.spread_path) >= 3
    assert spread.origin_platform != "Unknown"

    replay = run_backtest(features, bundle)
    assert replay.breakout_topics >= 4
    assert replay.early_watch_hits >= 3
    assert replay.short_lived_spikes >= 2
    assert replay.suppressed_short_spikes >= 1
    assert replay.mean_watch_lead_hours is not None and replay.mean_watch_lead_hours <= 24
    assert replay.median_watch_lead_hours is not None and replay.median_watch_lead_hours <= 24

    if DEEP_MODEL_PATH.exists():
        try:
            model, payload = load_gru(DEEP_MODEL_PATH)
            history = features[features["topic_id"] == "T-001"]
            score = predict_gru(model, payload, history.iloc[:60])
            assert score is None or 0 <= score <= 1
        except RuntimeError:
            # Core competition build remains valid without the optional PyTorch runtime.
            pass

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert all(str(h) in metrics["horizons"] for h in [1, 3, 6, 12, 24])

    app_text = (ROOT / "app.py").read_text(encoding="utf-8")
    assert app_text.count("file_uploader(") == 1
    assert "with st.sidebar" not in app_text
    for phrase in ["Viral DNA", "False-Hype", "What-If Simulator", "Model Replay", "Avg early warning"]:
        assert phrase in app_text

    print("PASS — TrendPulse AI v4 competition validation")
    print(f"  topic windows:             {len(features):,}")
    print(f"  genuine story:             {gd.label} · ETA {gd.breakout_eta_hours}h · confidence {gd.confidence:.0%}")
    print(f"  genuine authenticity:      {authenticity_score(gd.false_hype_risk):.0f}%")
    print(f"  false-hype story:          {hd.label} · risk {hd.false_hype_risk:.0f}/100")
    print(f"  viral DNA composite:       {dna.composite:.0f}/100")
    print(f"  platform path:             {' -> '.join(spread.spread_path)}")
    print(f"  sustained breakouts:       {replay.breakout_topics}")
    print(f"  average WATCH lead:        {replay.mean_watch_lead_hours:.1f}h")
    print(f"  median full-alert lead:    {replay.median_alert_lead_hours:.1f}h" if replay.median_alert_lead_hours is not None else "  median full-alert lead:    —")
    print(f"  short spikes suppressed:   {replay.suppressed_short_spikes}/{replay.short_lived_spikes}")
    print("  CSV uploaders in UI:       1 (optional, centralized)")
    print("  sidebar navigation:        removed")


if __name__ == "__main__":
    main()
