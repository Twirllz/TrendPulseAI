import pandas as pd

from src.data import aggregate_windows, expected_schema, normalize_input


def test_expected_schema_normalizes_and_aggregates():
    raw = expected_schema()
    normalized, report = normalize_input(raw)
    assert report.rows_valid == 1
    assert report.topics == 1
    windows = aggregate_windows(normalized, "1h")
    assert len(windows) == 1
    assert windows.iloc[0]["mentions"] == 120
    assert windows.iloc[0]["cross_platform_presence"] == 1


def test_alias_columns_are_supported():
    raw = pd.DataFrame(
        {
            "Timestamp": ["2026-01-01 10:00", "2026-01-01 11:00"],
            "Category": ["A", "A"],
            "Platform": ["P1", "P1"],
            "Likes": [10, 12],
            "Comments": [2, 3],
            "Shares": [1, 2],
            "Views": [100, 120],
        }
    )
    normalized, report = normalize_input(raw)
    assert report.inferred_mentions is True
    assert report.inferred_unique_users is True
    assert normalized["topic_id"].nunique() == 1
