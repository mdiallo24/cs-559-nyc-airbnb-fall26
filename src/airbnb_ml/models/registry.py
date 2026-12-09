"""Common nine-family model factory and JSON-safe parameter records."""

import math

from airbnb_ml.config import MODELS
from airbnb_ml.models.linear.regressors import linear_estimator
from airbnb_ml.models.ensembles.regressors import ensemble_estimator
from airbnb_ml.preprocessing.targets import build_regression_pipeline


MODEL_ORDER = ("dummy", "ols", "ridge", "lasso", "polynomial_ridge", "decision_tree",
               "random_forest", "gradient_boosting", "xgboost")
LINEAR_FAMILIES = frozenset(MODEL_ORDER[:5])


def build_model(config, *, profile="standard"):
    if config.model not in MODELS or profile not in {"standard", "smoke"}:
        raise ValueError("Unknown model family or estimator profile")
    if config.model in LINEAR_FAMILIES:
        estimator = linear_estimator(config.model, seed=config.seed, n_jobs=config.n_jobs)
    else:
        estimator = ensemble_estimator(config.model, seed=config.seed, n_jobs=config.n_jobs, profile=profile)
    return build_regression_pipeline(estimator, config)


def json_parameters(value):
    """Encode NaN parameters explicitly; never write invalid JSON numeric values."""
    if isinstance(value, dict):
        return {key: json_parameters(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_parameters(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        return json_parameters(value.item())
    raise TypeError(f"Unsupported parameter type: {type(value).__name__}")
