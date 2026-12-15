"""Minimal logistic-regression classifier (numpy only) for learned gestures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class LogisticModel:
    def __init__(self, weights: np.ndarray, bias: float, mean: np.ndarray, std: np.ndarray, meta: dict | None = None):
        self.w = np.asarray(weights, dtype=np.float64)
        self.b = float(bias)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.meta = meta or {}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = ((np.atleast_2d(x) - self.mean) / self.std) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, l2: float = 1e-2, epochs: int = 2000, lr: float = 0.1) -> "LogisticModel":
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-6
        Xs = (X - mean) / std
        w = np.zeros(X.shape[1])
        b = 0.0
        # Balance classes so a lopsided dataset doesn't bias the threshold.
        pos = max(1, int(y.sum()))
        neg = max(1, len(y) - pos)
        sw = np.where(y > 0.5, len(y) / (2 * pos), len(y) / (2 * neg))
        for _ in range(epochs):
            p = 1.0 / (1.0 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
            g = (p - y) * sw
            w -= lr * (Xs.T @ g / len(y) + l2 * w)
            b -= lr * g.mean()
        return cls(w, b, mean, std)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "weights": self.w.tolist(), "bias": self.b,
            "mean": self.mean.tolist(), "std": self.std.tolist(), "meta": self.meta,
        }))

    @classmethod
    def load(cls, path: Path) -> "LogisticModel":
        d = json.loads(Path(path).read_text())
        return cls(d["weights"], d["bias"], d["mean"], d["std"], d.get("meta"))
