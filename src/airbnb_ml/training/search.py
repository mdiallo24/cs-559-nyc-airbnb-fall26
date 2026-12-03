"""Seeded random search on the saved development folds, scored by dollar MAE."""

import time
import warnings

from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import ParameterSampler, cross_validate

from airbnb_ml.models.registry import build_model, json_parameters
from airbnb_ml.preprocessing.splits import development_cv

PARAM_PREFIX = "regressor__model__"
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
SEARCH_SPACES = {
    "dummy": {},
    "ols": {},
    "ridge": {"alpha": loguniform(1e-3, 1e3)},
    "polynomial_ridge": {"alpha": loguniform(1e-3, 1e3)},
    "lasso": {"alpha": loguniform(1e-4, 1e1)},
    "decision_tree": {"max_depth": [4, 6, 8, 10, 12, 16, 20, None],
                      "min_samples_leaf": randint(1, 101), "max_features": [None, "sqrt", 0.5]},
    "random_forest": {"max_depth": [None, 10, 20, 30], "min_samples_leaf": randint(1, 21),
                      "max_features": ["sqrt", 0.33, 0.5, 1.0]},
    "gradient_boosting": {"n_estimators": randint(100, 401), "learning_rate": loguniform(0.01, 0.2),
                          "max_depth": randint(2, 6), "min_samples_leaf": randint(1, 51),
                          "subsample": uniform(0.6, 0.4)},
    "xgboost": {"n_estimators": randint(200, 1001), "learning_rate": loguniform(0.01, 0.2),
                "max_depth": randint(3, 11), "min_child_weight": loguniform(1, 20),
                "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                "reg_lambda": loguniform(1e-2, 10), "reg_alpha": loguniform(1e-4, 1)},
}


def case_id(config) -> str:
    return f"{config.model}__{config.target_transform}__{config.feature_set}__{config.outlier_policy}"


def sample_candidates(family: str, n_iter: int, seed: int) -> list[dict]:
    space = SEARCH_SPACES[family]
    if not space:
        return [{}]
    return [json_parameters(dict(p)) for p in ParameterSampler(space, n_iter=n_iter, random_state=seed)]


def cv_scores(estimator, development, cv) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        result = cross_validate(estimator, development, development.price.to_numpy(dtype=float), cv=cv,
                                scoring=SCORING, n_jobs=1, error_score="raise")
        elapsed = time.perf_counter() - started
    mae, rmse, r2 = -result["test_mae"], -result["test_rmse"], result["test_r2"]
    return {"fold_mae": mae.tolist(), "fold_rmse": rmse.tolist(), "fold_r2": r2.tolist(),
            "mean_mae": float(mae.mean()), "std_mae": float(mae.std(ddof=1)),
            "mean_rmse": float(rmse.mean()), "mean_r2": float(r2.mean()), "fit_seconds": float(elapsed),
            "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}


def evaluate_params(config, params, development, profile) -> dict:
    estimator = build_model(config, profile=profile)
    estimator.set_params(**{PARAM_PREFIX + name: value for name, value in params.items()})
    return cv_scores(estimator, development, development_cv(development, config.cv_folds))


def _evaluate(config, params, development, profile):
    # Module-level lookup so tests can replace evaluate_params; picklable for worker processes.
    return evaluate_params(config, params, development, profile)


def tune_case(config, development, *, profile="standard", n_iter=None, workers=1) -> dict:
    candidates = sample_candidates(config.model, n_iter or config.search_iterations, config.seed)
    if workers == 1:
        scored = [_evaluate(config, params, development, profile) for params in candidates]
    else:
        scored = Parallel(n_jobs=workers)(delayed(_evaluate)(config, params, development, profile)
                                          for params in candidates)
    rows = [{"params": params, **scores} for params, scores in zip(candidates, scored)]
    converged = [row for row in rows if row["convergence_warnings"] == 0]
    if not converged:
        raise ValueError(f"No converged candidate for {case_id(config)}")
    best = min(converged, key=lambda row: row["mean_mae"])      # first sampled candidate wins ties
    return {"case_id": case_id(config), "model": config.model, "target_transform": config.target_transform,
            "feature_set": config.feature_set, "outlier_policy": config.outlier_policy,
            "outlier_quantile": config.outlier_quantile, "profile": profile, **best,
            "candidates": [{k: row[k] for k in ("params", "mean_mae", "std_mae", "convergence_warnings")}
                           for row in rows]}
