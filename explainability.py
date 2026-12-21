from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import MODEL_FEATURES


def _predict_probability(model: Any, x: pd.DataFrame) -> float:
    return float(model.predict_proba(x)[0, 1])


def local_feature_impacts(model: Any, row: pd.Series, reference: dict[str, float], top_n: int = 8) -> pd.DataFrame:
    """Return local probability impacts using SHAP when possible.

    The function understands sklearn Pipelines with an imputer + tree model. If SHAP is
    unavailable or incompatible, it falls back to one-feature counterfactual impacts.
    """
    x = pd.DataFrame([{f: float(row.get(f, 0.0)) for f in MODEL_FEATURES}])
    try:
        import shap  # type: ignore

        tree_model = model
        x_tree = x
        if hasattr(model, "named_steps") and "model" in model.named_steps:
            tree_model = model.named_steps["model"]
            if "imputer" in model.named_steps:
                transformed = model.named_steps["imputer"].transform(x)
                x_tree = pd.DataFrame(transformed, columns=MODEL_FEATURES)
        explainer = shap.TreeExplainer(tree_model)
        values = explainer.shap_values(x_tree)
        if isinstance(values, list):
            values = values[-1]
        arr = np.asarray(values)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        impacts = arr[0]
        result = pd.DataFrame({"feature": MODEL_FEATURES, "impact": impacts, "value": x.iloc[0].values})
        return result.reindex(result["impact"].abs().sort_values(ascending=False).index).head(top_n).reset_index(drop=True)
    except Exception:
        base = _predict_probability(model, x)
        impacts = []
        for feature in MODEL_FEATURES:
            x_cf = x.copy()
            x_cf.loc[0, feature] = float(reference.get(feature, x_cf.loc[0, feature]))
            cf = _predict_probability(model, x_cf)
            impacts.append((feature, base - cf, float(x.loc[0, feature])))
        result = pd.DataFrame(impacts, columns=["feature", "impact", "value"])
        return result.reindex(result["impact"].abs().sort_values(ascending=False).index).head(top_n).reset_index(drop=True)


def human_explanations(impacts: pd.DataFrame) -> list[str]:
    friendly = {
        "mention_growth_rate": "mention growth",
        "share_ratio": "share ratio",
        "share_velocity": "share velocity",
        "acceleration": "growth acceleration",
        "unique_user_growth": "unique-user growth",
        "z_score": "activity anomaly",
        "cross_platform_presence": "cross-platform presence",
        "sentiment_change": "sentiment shift",
        "trend_consistency": "growth consistency",
        "engagement_velocity": "engagement velocity",
        "momentum_score": "composite momentum",
        "platform_growth_count": "number of growing platforms",
    }
    messages: list[str] = []
    for _, item in impacts.head(5).iterrows():
        name = friendly.get(str(item["feature"]), str(item["feature"]).replace("_", " "))
        direction = "raises" if float(item["impact"]) >= 0 else "reduces"
        messages.append(f"{name.title()} {direction} the predicted breakout probability.")
    return messages
