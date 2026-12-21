# Model Card — TrendPulse AI v4.0

## Intended use

Early-warning decision support for anonymous online-topic time series. The system estimates breakout probability, future growth, confidence, authenticity/false-hype risk, lifecycle and recommended action.

It is not intended to identify individuals, infer protected traits, prove manipulation, or guarantee future virality.

## Inputs

Hourly or event-level anonymous topic/platform signals including mentions/posts, engagement, views, unique-user aggregates, timestamps, platform/source, sentiment and optional text/embeddings for clustering.

## Feature layer

Leakage-safe growth, velocity, acceleration, engagement, audience expansion, rolling baselines, anomaly, cross-platform diversity, source concentration, persistence and momentum features.

## Tabular ensemble

For each 1h/3h/6h/12h/24h horizon:

- Random Forest classifier
- HistGradientBoosting classifier
- XGBoost classifier when available
- validation PR-AUC weighted probability ensemble
- Random Forest + HistGradientBoosting growth-regression ensemble

A Logistic Regression baseline is retained for comparison.

## Temporal deep model

A compact GRU consumes the latest 12 windows of early-trend features and predicts the 6-hour breakout target. Its signal is used as a supporting component rather than replacing the explainable tabular ensemble.

## Confidence

Confidence is separate from probability and combines held-out reliability, model-member agreement, observed-signal alignment and available history. When the GRU is available, its agreement also influences the final confidence indirectly through ensemble agreement.

## False-Hype Guard

The guard uses anonymous aggregate behavior: platform diversity, source concentration, sharing, unique-user growth, persistence, spread growth, anomaly and deceleration. It estimates fragility / short-lived hype risk only.

## Explainability

Local explanation uses SHAP on the Random Forest member when compatible. A one-feature counterfactual fallback is available if SHAP cannot execute.

## Evaluation design

Training uses chronological splits rather than random shuffled train/test splits. Metrics include ROC-AUC, PR-AUC, F1, Brier score and growth MAE. Historical Replay evaluates bounded pre-breakout lead time and suppression of short-lived spikes.

## Important limitation

The packaged temporal benchmark is synthetic. Its replay scores demonstrate the pipeline reproducibly and must not be described as external real-world validation. Load a real historical temporal stream before making a real-world performance claim.
