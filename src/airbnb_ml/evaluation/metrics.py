"""Dollar-scale metrics and seeded bootstrap intervals for the held-out comparison."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def regression_metrics(y, pred) -> dict:
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)), "median_ae": float(median_absolute_error(y, pred))}


def _bootstrap_means(values: np.ndarray, seed: int, n: int, groups=None) -> np.ndarray:
    """Percentile-bootstrap means. With `groups`, resample whole groups (a cluster bootstrap).

    Each replicate draws as many group labels as there are groups, with replacement, takes every row of each
    drawn group and averages over rows, using per-group sums and counts computed once.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        return np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)])
    labels = np.asarray(groups)
    if len(labels) != len(values):
        raise ValueError("groups must have one label per row")
    _, inverse = np.unique(labels, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(float)
    draws = (rng.integers(0, len(sums), len(sums)) for _ in range(n))
    return np.array([sums[d].sum() / counts[d].sum() for d in draws])


def bootstrap_mae_ci(y, pred, *, seed, n=2000, groups=None):
    errors = np.abs(np.asarray(y, float) - np.asarray(pred, float))
    means = _bootstrap_means(errors, seed, n, groups)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_mae_difference(y, pred_a, pred_b, *, seed, n=2000, groups=None) -> dict:
    y = np.asarray(y, float)
    difference = np.abs(y - np.asarray(pred_a, float)) - np.abs(y - np.asarray(pred_b, float))
    means = _bootstrap_means(difference, seed, n, groups)
    return {"mean": float(difference.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5))}
