"""Dollar-scale metrics and seeded bootstrap intervals for the held-out comparison."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def regression_metrics(y, pred) -> dict:
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)), "median_ae": float(median_absolute_error(y, pred))}


def _bootstrap_means(values: np.ndarray, seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)])


def bootstrap_mae_ci(y, pred, *, seed, n=2000):
    means = _bootstrap_means(np.abs(np.asarray(y, float) - np.asarray(pred, float)), seed, n)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_mae_difference(y, pred_a, pred_b, *, seed, n=2000) -> dict:
    y = np.asarray(y, float)
    difference = np.abs(y - np.asarray(pred_a, float)) - np.abs(y - np.asarray(pred_b, float))
    means = _bootstrap_means(difference, seed, n)
    return {"mean": float(difference.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5))}
