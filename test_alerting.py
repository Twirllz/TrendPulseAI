import pandas as pd

from src.alerting import decide_alert, false_hype_risk


def test_false_hype_is_penalized():
    genuine = pd.Series(
        {
            "z_score": 3.5,
            "share_ratio": 0.16,
            "unique_user_growth": 0.55,
            "cross_platform_presence": 4,
            "trend_consistency": 0.75,
            "acceleration": 0.4,
            "momentum_score": 84,
            "platform_growth_count": 3,
            "mention_growth_rate": 0.5,
        }
    )
    hype = genuine.copy()
    hype["share_ratio"] = 0.02
    hype["unique_user_growth"] = -0.1
    hype["cross_platform_presence"] = 1
    hype["trend_consistency"] = 0.25
    assert false_hype_risk(hype) > false_hype_risk(genuine)


def test_high_alert_requires_multi_signal_support():
    row = pd.Series(
        {
            "z_score": 3.2,
            "share_ratio": 0.14,
            "unique_user_growth": 0.42,
            "cross_platform_presence": 4,
            "trend_consistency": 0.75,
            "acceleration": 0.35,
            "momentum_score": 86,
            "platform_growth_count": 3,
            "mention_growth_rate": 0.52,
        }
    )
    decision = decide_alert(row, {1: .70, 3: .78, 6: .86, 12: .90, 24: .92}, {1: .25, 3: .45, 6: .8, 12: 1.2, 24: 1.8}, .78)
    assert decision.level == "high"
