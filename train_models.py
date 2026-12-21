from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEEP_MODEL_PATH, DEMO_DATA_PATH, METRICS_PATH, MODEL_BUNDLE_PATH
from src.data import aggregate_windows, normalize_input
from src.deep_temporal import train_gru
from src.demo_generator import generate_demo
from src.feature_engineering import engineer_features
from src.labels import add_future_targets
from src.modeling import train_bundle


def main() -> None:
    print("[1/5] Generating reproducible temporal demo data...")
    raw = generate_demo(DEMO_DATA_PATH)
    normalized, report = normalize_input(raw)
    print(f"      rows={len(normalized):,}, topics={report.topics}, platforms={report.platforms}")

    print("[2/5] Aggregating hourly windows...")
    windows = aggregate_windows(normalized, freq="1h")
    print(f"      topic-windows={len(windows):,}")

    print("[3/5] Engineering early-virality features and future targets...")
    featured = engineer_features(windows)
    labeled = add_future_targets(featured)

    print("[4/5] Training temporal ML ensemble (RF + HistGB + optional XGBoost)...")
    bundle = train_bundle(labeled)
    MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    deep_status: dict[str, object] = {"enabled": False}
    print("[5/5] Training optional GRU temporal model...")
    try:
        meta = train_gru(labeled, DEEP_MODEL_PATH, horizon=6)
        deep_status = {"enabled": True, **meta.__dict__}
        print(f"      GRU test F1={meta.test_f1:.3f}")
    except Exception as exc:
        print(f"      Deep model skipped: {exc}")
        deep_status = {"enabled": False, "reason": str(exc)}

    metrics = bundle.metrics.copy()
    metrics["ensemble_reliability"] = bundle.reliability
    metrics["deep_temporal"] = deep_status
    metrics["data"] = {
        "source": "reproducible synthetic temporal demo calibrated for the competition workflow",
        "raw_rows": len(raw),
        "topic_windows": len(windows),
        "topics": int(windows["topic_id"].nunique()),
        "platforms": int(normalized["platform"].nunique()),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nTraining complete.")
    print(f"Model bundle: {MODEL_BUNDLE_PATH}")
    print(f"Metrics:      {METRICS_PATH}")


if __name__ == "__main__":
    main()
