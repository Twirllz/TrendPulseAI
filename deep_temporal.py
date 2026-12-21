from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DEEP_FEATURES, SEQUENCE_LENGTH


@dataclass
class DeepMetadata:
    features: list[str]
    sequence_length: int
    mean: list[float]
    std: list[float]
    hidden_size: int
    target_horizon: int
    test_accuracy: float
    test_f1: float


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except Exception as exc:
        raise RuntimeError("PyTorch is required for the optional GRU temporal model.") from exc


def _build_sequences(df: pd.DataFrame, target_col: str, sequence_length: int):
    Xs: list[np.ndarray] = []
    ys: list[float] = []
    times: list[pd.Timestamp] = []
    for _, group in df.sort_values("timestamp").groupby("topic_id"):
        values = group[DEEP_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        target = group[target_col].to_numpy()
        timestamps = pd.to_datetime(group["timestamp"]).to_numpy()
        for idx in range(sequence_length - 1, len(group)):
            if pd.isna(target[idx]):
                continue
            Xs.append(values[idx - sequence_length + 1 : idx + 1])
            ys.append(float(target[idx]))
            times.append(pd.Timestamp(timestamps[idx]))
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(times)


def _model_class(nn):
    class GRUNet(nn.Module):
        def __init__(self, n_features: int, hidden_size: int = 24):
            super().__init__()
            self.gru = nn.GRU(n_features, hidden_size, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Dropout(0.12), nn.Linear(16, 1))

        def forward(self, x):
            _, hidden = self.gru(x)
            return self.head(hidden[-1]).squeeze(-1)

    return GRUNet


def train_gru(
    labeled: pd.DataFrame,
    output_path: str | Path,
    horizon: int = 6,
    sequence_length: int = SEQUENCE_LENGTH,
    epochs: int = 14,
    hidden_size: int = 24,
    seed: int = 42,
) -> DeepMetadata:
    torch, nn = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    target_col = f"viral_target_{horizon}h"
    X, y, times = _build_sequences(labeled, target_col, sequence_length)
    if len(X) < 100:
        raise ValueError("Not enough sequences to train the GRU model.")

    order = np.argsort(times)
    X, y = X[order], y[order]
    cut = max(1, int(len(X) * 0.82))
    X_train, X_test = X[:cut], X[cut:]
    y_train, y_test = y[:cut], y[cut:]

    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    std = np.where(std < 1e-5, 1.0, std)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    GRUNet = _model_class(nn)
    model = GRUNet(X_train.shape[-1], hidden_size=hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], dtype=torch.float32))

    X_tensor = torch.from_numpy(X_train)
    y_tensor = torch.from_numpy(y_train)
    batch = 96
    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(X_tensor))
        for start in range(0, len(X_tensor), batch):
            idx = permutation[start : start + batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_tensor[idx])
            loss = loss_fn(logits, y_tensor[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.from_numpy(X_test))).cpu().numpy()
    pred = (prob >= 0.5).astype(int)
    true = y_test.astype(int)
    accuracy = float((pred == true).mean())
    tp = float(((pred == 1) & (true == 1)).sum())
    fp = float(((pred == 1) & (true == 0)).sum())
    fn = float(((pred == 0) & (true == 1)).sum())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    payload = {
        "state_dict": model.state_dict(),
        "features": list(DEEP_FEATURES),
        "sequence_length": sequence_length,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "hidden_size": hidden_size,
        "target_horizon": horizon,
        "test_accuracy": accuracy,
        "test_f1": float(f1),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    return DeepMetadata(**{k: payload[k] for k in DeepMetadata.__annotations__})


def load_gru(path: str | Path):
    torch, nn = _require_torch()
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    GRUNet = _model_class(nn)
    model = GRUNet(len(payload["features"]), hidden_size=int(payload["hidden_size"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def predict_gru(model, payload: dict[str, Any], topic_history: pd.DataFrame) -> float | None:
    torch, _ = _require_torch()
    seq_len = int(payload["sequence_length"])
    features = list(payload["features"])
    if len(topic_history) < seq_len:
        return None
    seq = (
        topic_history.sort_values("timestamp")[features]
        .tail(seq_len)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    seq = (seq - mean) / np.where(std < 1e-5, 1.0, std)
    with torch.no_grad():
        logit = model(torch.from_numpy(seq[None, :, :]))
        return float(torch.sigmoid(logit).item())
