from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def _suggest_cluster_count(n_rows: int, max_clusters: int = 12) -> int:
    if n_rows < 8:
        return 1
    return int(np.clip(round(math.sqrt(n_rows / 3)), 2, max_clusters))


def _top_terms(matrix, vectorizer: TfidfVectorizer, labels: np.ndarray, k: int) -> dict[int, str]:
    terms = np.asarray(vectorizer.get_feature_names_out())
    names: dict[int, str] = {}
    for cluster in range(k):
        rows = matrix[labels == cluster]
        if rows.shape[0] == 0:
            names[cluster] = f"Topic {cluster + 1}"
            continue
        center = np.asarray(rows.mean(axis=0)).ravel()
        idx = center.argsort()[-3:][::-1]
        label = " · ".join(terms[idx]) if len(idx) else f"Topic {cluster + 1}"
        names[cluster] = label.title()
    return names


def assign_topics(df: pd.DataFrame, n_clusters: int | None = None) -> pd.DataFrame:
    """Assign a topic_id if the input does not already contain one.

    Priority: existing topic_id -> precomputed embedding_* columns -> topic_text TF-IDF.
    """
    out = df.copy()
    if "topic_id" in out.columns and out["topic_id"].notna().any():
        out["topic_id"] = out["topic_id"].astype(str)
        if "topic_label" not in out:
            out["topic_label"] = out["topic_id"]
        return out

    embedding_cols = [c for c in out.columns if re.fullmatch(r"embedding_?\d+", c.lower())]
    k = n_clusters or _suggest_cluster_count(len(out))
    k = min(k, max(1, len(out)))

    if len(embedding_cols) >= 2:
        matrix = out[embedding_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
        if k == 1:
            labels = np.zeros(len(out), dtype=int)
        else:
            labels = MiniBatchKMeans(n_clusters=k, random_state=42, n_init="auto", batch_size=256).fit_predict(matrix)
        out["topic_id"] = [f"T-{x + 1:03d}" for x in labels]
        out["topic_label"] = out["topic_id"]
        return out

    if "topic_text" not in out.columns:
        raise ValueError("Input needs either topic_id, topic_text/keywords, or embedding_* columns.")

    texts = out["topic_text"].fillna("").astype(str)
    if texts.str.strip().eq("").all():
        raise ValueError("topic_text is present but empty; topic clustering cannot be performed.")

    if k == 1:
        labels = np.zeros(len(out), dtype=int)
        names = {0: "Single Topic"}
    else:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            min_df=1,
            max_df=0.98,
            ngram_range=(1, 2),
            max_features=2500,
        )
        matrix = vectorizer.fit_transform(texts)
        labels = MiniBatchKMeans(n_clusters=k, random_state=42, n_init="auto", batch_size=256).fit_predict(matrix)
        names = _top_terms(matrix, vectorizer, labels, k)

    out["topic_id"] = [f"T-{x + 1:03d}" for x in labels]
    out["topic_label"] = [names[int(x)] for x in labels]
    return out
