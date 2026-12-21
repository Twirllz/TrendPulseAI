from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import HORIZONS, MODEL_FEATURES, RANDOM_STATE


@dataclass
class ModelBundle:
    classifiers: dict[int, dict[str, Any]]
    regressors: dict[int, dict[str, Any]]
    metrics: dict[str, Any]
    feature_reference: dict[str, float]
    model_features: list[str]
    reliability: float


def _clean_training_frame(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    cols = MODEL_FEATURES + [target_col, "timestamp", "topic_id"]
    frame = df[[c for c in cols if c in df.columns]].copy()
    frame = frame[frame[target_col].notna()].copy()
    return frame.replace([np.inf, -np.inf], np.nan)


def _time_split(frame: pd.DataFrame, train_frac: float = 0.70, valid_frac: float = 0.15):
    timestamps = np.array(sorted(pd.to_datetime(frame["timestamp"]).dropna().unique()))
    if len(timestamps) < 10:
        n = len(frame)
        a = max(1, int(n * train_frac))
        b = max(a + 1, int(n * (train_frac + valid_frac)))
        ordered = frame.sort_values("timestamp")
        return ordered.iloc[:a], ordered.iloc[a:b], ordered.iloc[b:]
    t1 = timestamps[max(1, int(len(timestamps) * train_frac)) - 1]
    t2 = timestamps[max(2, int(len(timestamps) * (train_frac + valid_frac))) - 1]
    train = frame[pd.to_datetime(frame["timestamp"]) <= t1]
    valid = frame[(pd.to_datetime(frame["timestamp"]) > t1) & (pd.to_datetime(frame["timestamp"]) <= t2)]
    test = frame[pd.to_datetime(frame["timestamp"]) > t2]
    return train, valid, test


def _classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    y = np.asarray(y_true).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, proba)) if len(np.unique(y)) > 1 else 0.0,
        "brier": float(brier_score_loss(y, proba)),
    }
    out["roc_auc"] = float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else 0.5
    return out


def _make_rf_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=280,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


def _make_hgb_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=220,
        max_leaf_nodes=25,
        l2_regularization=0.15,
        random_state=RANDOM_STATE,
    )


def _make_rf_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=220,
        max_depth=10,
        min_samples_leaf=4,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


def _make_hgb_regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=200,
        max_leaf_nodes=25,
        l2_regularization=0.15,
        random_state=RANDOM_STATE,
        loss="absolute_error",
    )


def _fit_optional_xgb_classifier(X, y):
    try:
        from xgboost import XGBClassifier  # type: ignore

        model = XGBClassifier(
            n_estimators=240,
            max_depth=5,
            learning_rate=0.045,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        model.fit(X, y)
        return model
    except Exception:
        return None


def train_bundle(labeled: pd.DataFrame, horizons=HORIZONS) -> ModelBundle:
    classifiers: dict[int, dict[str, Any]] = {}
    regressors: dict[int, dict[str, Any]] = {}
    metrics: dict[str, Any] = {"horizons": {}, "baselines": {}}

    feature_reference = {
        feature: float(pd.to_numeric(labeled[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).median())
        for feature in MODEL_FEATURES
    }

    reliability_values: list[float] = []

    for horizon in horizons:
        target = f"viral_target_{horizon}h"
        growth_target = f"future_growth_{horizon}h"
        frame = _clean_training_frame(labeled, target)
        frame[growth_target] = pd.to_numeric(labeled.loc[frame.index, growth_target], errors="coerce")
        frame = frame[frame[growth_target].notna()].copy()
        train, valid, test = _time_split(frame)
        if min(len(train), len(valid), len(test)) < 10:
            raise ValueError(f"Not enough time-series rows to train horizon {horizon}h.")

        X_train = train[MODEL_FEATURES]
        y_train = train[target].astype(int)
        X_valid = valid[MODEL_FEATURES]
        y_valid = valid[target].astype(int)
        X_test = test[MODEL_FEATURES]
        y_test = test[target].astype(int)

        if y_train.nunique() < 2:
            raise ValueError(f"Training target for {horizon}h contains only one class.")

        rf = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", _make_rf_classifier())])
        hgb = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", _make_hgb_classifier())])
        rf.fit(X_train, y_train)
        hgb.fit(X_train, y_train)

        optional_xgb = _fit_optional_xgb_classifier(X_train.fillna(X_train.median()), y_train)
        candidates: dict[str, Any] = {"random_forest": rf, "hist_gradient_boosting": hgb}
        if optional_xgb is not None:
            candidates["xgboost"] = optional_xgb

        validation_scores: dict[str, float] = {}
        for name, model in candidates.items():
            xval = X_valid.fillna(X_train.median()) if name == "xgboost" else X_valid
            validation_scores[name] = _classification_metrics(y_valid, model.predict_proba(xval)[:, 1])["pr_auc"]
        raw_weights = {name: max(score, 0.05) for name, score in validation_scores.items()}
        total_weight = sum(raw_weights.values())
        weights = {name: value / total_weight for name, value in raw_weights.items()}

        def ensemble_proba(X):
            out = np.zeros(len(X), dtype=float)
            for name, model in candidates.items():
                xdata = X.fillna(X_train.median()) if name == "xgboost" else X
                out += weights[name] * model.predict_proba(xdata)[:, 1]
            return np.clip(out, 0, 1)

        test_proba = ensemble_proba(X_test)
        horizon_metrics = _classification_metrics(y_test, test_proba)
        horizon_metrics["positive_rate_test"] = float(y_test.mean())
        horizon_metrics["validation_weights"] = weights
        metrics["horizons"][str(horizon)] = horizon_metrics
        reliability_values.append(
            float(np.clip(
                0.50 * horizon_metrics["roc_auc"]
                + 0.30 * (1.0 - horizon_metrics["brier"])
                + 0.20 * horizon_metrics["f1"],
                0.0,
                1.0,
            ))
        )

        # Logistic baseline is deliberately simple and included for scientific comparison.
        baseline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        baseline.fit(X_train, y_train)
        metrics["baselines"][str(horizon)] = _classification_metrics(y_test, baseline.predict_proba(X_test)[:, 1])

        classifiers[horizon] = {
            "models": candidates,
            "weights": weights,
            "training_medians": X_train.median(numeric_only=True).to_dict(),
        }

        # Growth forecast ensemble.
        y_growth_train = train[growth_target].clip(-0.95, 20.0)
        y_growth_test = test[growth_target].clip(-0.95, 20.0)
        rfr = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", _make_rf_regressor())])
        hgr = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", _make_hgb_regressor())])
        rfr.fit(X_train, y_growth_train)
        hgr.fit(X_train, y_growth_train)
        pred_growth = 0.45 * rfr.predict(X_test) + 0.55 * hgr.predict(X_test)
        mae = float(mean_absolute_error(y_growth_test, pred_growth))
        metrics["horizons"][str(horizon)]["growth_mae"] = mae
        regressors[horizon] = {"random_forest": rfr, "hist_gradient_boosting": hgr, "weights": (0.45, 0.55)}

    reliability = float(np.mean(reliability_values)) if reliability_values else 0.5
    return ModelBundle(
        classifiers=classifiers,
        regressors=regressors,
        metrics=metrics,
        feature_reference=feature_reference,
        model_features=list(MODEL_FEATURES),
        reliability=reliability,
    )


def predict_bundle(bundle: ModelBundle, row: pd.Series) -> tuple[dict[int, float], dict[int, float]]:
    X = pd.DataFrame([{f: float(row.get(f, 0.0)) for f in bundle.model_features}])
    probabilities: dict[int, float] = {}
    growth: dict[int, float] = {}

    for horizon, spec in bundle.classifiers.items():
        p = 0.0
        for name, model in spec["models"].items():
            xdata = X.fillna(pd.Series(spec.get("training_medians", {}))) if name == "xgboost" else X
            p += float(spec["weights"][name]) * float(model.predict_proba(xdata)[:, 1][0])
        probabilities[int(horizon)] = float(np.clip(p, 0, 1))

    for horizon, spec in bundle.regressors.items():
        w1, w2 = spec["weights"]
        pred = w1 * spec["random_forest"].predict(X)[0] + w2 * spec["hist_gradient_boosting"].predict(X)[0]
        growth[int(horizon)] = float(np.clip(pred, -0.95, 20.0))

    return probabilities, growth


def get_explainable_tree(bundle: ModelBundle, horizon: int = 6):
    """Return the underlying RF tree estimator (after imputation) for SHAP."""
    pipe = bundle.classifiers[horizon]["models"]["random_forest"]
    return pipe.named_steps["model"], pipe.named_steps["imputer"]


def predict_bundle_detailed(bundle: ModelBundle, row: pd.Series) -> tuple[dict[int, float], dict[int, float], float, dict[int, dict[str, float]]]:
    """Predict with member-level diagnostics for model confidence.

    Agreement is 1.0 when ensemble members closely agree and decreases as their
    probability dispersion grows. The public probability remains the same weighted
    ensemble used by ``predict_bundle``.
    """
    X = pd.DataFrame([{f: float(row.get(f, 0.0)) for f in bundle.model_features}])
    probabilities: dict[int, float] = {}
    growth: dict[int, float] = {}
    members: dict[int, dict[str, float]] = {}
    agreement_values: list[float] = []

    for horizon, spec in bundle.classifiers.items():
        member_probs: dict[str, float] = {}
        p = 0.0
        for name, model in spec["models"].items():
            xdata = X.fillna(pd.Series(spec.get("training_medians", {}))) if name == "xgboost" else X
            member_p = float(model.predict_proba(xdata)[:, 1][0])
            member_probs[name] = member_p
            p += float(spec["weights"][name]) * member_p
        probabilities[int(horizon)] = float(np.clip(p, 0, 1))
        members[int(horizon)] = member_probs
        if len(member_probs) > 1:
            dispersion = float(np.std(list(member_probs.values())))
            agreement_values.append(float(np.clip(1.0 - dispersion / 0.30, 0.0, 1.0)))
        else:
            agreement_values.append(0.75)

    for horizon, spec in bundle.regressors.items():
        w1, w2 = spec["weights"]
        pred = w1 * spec["random_forest"].predict(X)[0] + w2 * spec["hist_gradient_boosting"].predict(X)[0]
        growth[int(horizon)] = float(np.clip(pred, -0.95, 20.0))

    agreement = float(np.mean(agreement_values)) if agreement_values else 0.75
    return probabilities, growth, agreement, members


def predict_frame_detailed(bundle: ModelBundle, frame: pd.DataFrame) -> pd.DataFrame:
    """Vectorized ensemble predictions for replay/backtesting."""
    X = frame[bundle.model_features].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame(index=frame.index)
    horizon_agreements: list[np.ndarray] = []

    for horizon, spec in bundle.classifiers.items():
        member_arrays: list[np.ndarray] = []
        ensemble = np.zeros(len(X), dtype=float)
        medians = pd.Series(spec.get("training_medians", {}))
        for name, model in spec["models"].items():
            xdata = X.fillna(medians) if name == "xgboost" else X
            arr = np.asarray(model.predict_proba(xdata)[:, 1], dtype=float)
            member_arrays.append(arr)
            ensemble += float(spec["weights"][name]) * arr
        out[f"prob_{int(horizon)}h"] = np.clip(ensemble, 0, 1)
        if len(member_arrays) > 1:
            dispersion = np.std(np.column_stack(member_arrays), axis=1)
            horizon_agreements.append(np.clip(1.0 - dispersion / 0.30, 0.0, 1.0))
        else:
            horizon_agreements.append(np.full(len(X), 0.75))

    for horizon, spec in bundle.regressors.items():
        w1, w2 = spec["weights"]
        pred = w1 * spec["random_forest"].predict(X) + w2 * spec["hist_gradient_boosting"].predict(X)
        out[f"growth_{int(horizon)}h"] = np.clip(pred, -0.95, 20.0)

    out["model_agreement"] = np.mean(np.column_stack(horizon_agreements), axis=1) if horizon_agreements else 0.75
    return out
