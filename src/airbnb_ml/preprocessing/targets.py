"""Training-only target caps and dollar-scale prediction for raw/log models."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from airbnb_ml.features.definitions import LINEAR_MODELS
from airbnb_ml.preprocessing.pipelines import DenseTransformer, build_preprocessor


class PriceRegressor(RegressorMixin, BaseEstimator):
    """Keep caps and target transforms inside each cloned estimator fit.

    ``regressor`` is normally a pipeline containing preprocessing and a model.
    Scorers receive inverse-transformed, nonnegative dollar predictions; the
    original validation/test targets are never modified.
    """

    def __init__(self, regressor, *, target_transform="raw", cap_quantile=None, prediction_floor=0.0):
        self.regressor = regressor
        self.target_transform = target_transform
        self.cap_quantile = cap_quantile
        self.prediction_floor = prediction_floor

    def fit(self, X, y):
        target = np.asarray(y, dtype=float)
        if target.ndim != 1 or len(target) != len(X) or not len(target):
            raise ValueError("Prices must be a nonempty one-dimensional target matching X")
        if not np.isfinite(target).all() or np.any(target <= 0):
            raise ValueError("Training prices must be finite and positive")
        if self.target_transform not in {"raw", "log1p"}:
            raise ValueError("target_transform must be raw or log1p")
        if self.prediction_floor != 0.0:
            raise ValueError("The protocol requires a zero-dollar prediction floor")
        q = self.cap_quantile
        if q is not None and (type(q) not in (int, float) or not np.isfinite(q) or not 0 < q < 1):
            raise ValueError("cap_quantile must be null or a finite number strictly between zero and one")
        self.cap_threshold_ = float(np.quantile(target, q)) if q is not None else None
        fitted_target = np.minimum(target, self.cap_threshold_) if q is not None else target.copy()
        self.estimator_ = TransformedTargetRegressor(
            regressor=clone(self.regressor),
            func=np.log1p if self.target_transform == "log1p" else None,
            inverse_func=np.expm1 if self.target_transform == "log1p" else None,
        ).fit(X, fitted_target)
        self.training_rows_ = len(target)
        if hasattr(self.estimator_, "n_features_in_"):
            self.n_features_in_ = self.estimator_.n_features_in_
        if hasattr(self.estimator_, "feature_names_in_"):
            self.feature_names_in_ = self.estimator_.feature_names_in_
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        predicted = np.asarray(self.estimator_.predict(X), dtype=float)
        if predicted.shape != (len(X),) or not np.isfinite(predicted).all():
            raise ValueError("Estimator returned invalid dollar predictions")
        return np.maximum(0.0, predicted)


def build_regression_pipeline(estimator, config) -> PriceRegressor:
    """Compose a supplied estimator with the configured feature/target policy."""
    if config.model == "dummy" and (config.target_transform != "raw" or config.outlier_policy != "none"):
        raise ValueError("The median reference must use raw dollars with no target cap")
    steps = [("preprocess", build_preprocessor(
        config.feature_set, scale_numeric=config.model in LINEAR_MODELS,
        polynomial=config.model == "polynomial_ridge",
    ))]
    if config.model == "xgboost":
        steps.append(("dense", DenseTransformer()))
    steps.append(("model", clone(estimator)))
    pipeline = Pipeline(steps)
    return PriceRegressor(
        pipeline, target_transform=config.target_transform,
        cap_quantile=config.outlier_quantile if config.outlier_policy == "train_quantile_cap" else None,
        prediction_floor=config.prediction_floor,
    )
