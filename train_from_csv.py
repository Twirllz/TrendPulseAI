from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEEP_MODEL_PATH, METRICS_PATH, MODEL_BUNDLE_PATH
from src.data import aggregate_windows, normalize_input
from src.deep_temporal import train_gru
from src.feature_engineering import engineer_features
from src.labels import add_future_targets
from src.modeling import train_bundle


def parse_args():
    parser = argparse.ArgumentParser(description="Train Viral Content Analyzer on a historical temporal CSV.")
    parser.add_argument("csv", type=Path, help="Historical anonymous temporal CSV.")
    parser.add_argument("--bundle", type=Path, default=MODEL_BUNDLE_PATH, help="Output joblib model bundle.")
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH, help="Output metrics JSON.")
    parser.add_argument("--deep-model", type=Path, default=DEEP_MODEL_PATH, help="Output GRU state file.")
    parser.add_argument("--skip-deep", action="store_true", help="Skip GRU training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.csv)
    normalized, report = normalize_input(raw)
    windows = aggregate_windows(normalized, "1h")
    featured = engineer_features(windows)
    labeled = add_future_targets(featured)

    if len(labeled) < 300:
        raise SystemExit("Need at least ~300 topic-windows for a meaningful chronological train/validation/test split.")

    bundle = train_bundle(labeled)
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.bundle, compress=3)

    deep_status = {"enabled": False}
    if not args.skip_deep:
        try:
            meta = train_gru(labeled, args.deep_model, horizon=6)
            deep_status = {"enabled": True, **meta.__dict__}
        except Exception as exc:
            deep_status = {"enabled": False, "reason": str(exc)}

    metrics = bundle.metrics.copy()
    metrics["ensemble_reliability"] = bundle.reliability
    metrics["deep_temporal"] = deep_status
    metrics["data"] = {
        "source": str(args.csv),
        "raw_rows": int(len(raw)),
        "topic_windows": int(len(windows)),
        "topics": int(report.topics),
        "platforms": int(report.platforms),
        "start": str(report.start_time),
        "end": str(report.end_time),
        "warnings": list(report.warnings),
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model bundle to: {args.bundle}")
    print(f"Saved metrics to:      {args.metrics}")
    if report.warnings:
        print("Data warnings:")
        for warning in report.warnings:
            print(f" - {warning}")


if __name__ == "__main__":
    main()
