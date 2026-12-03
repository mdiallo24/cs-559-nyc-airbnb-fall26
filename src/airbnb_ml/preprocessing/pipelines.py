"""Cloneable, fold-local feature selection, imputation, encoding, and scaling."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.utils.validation import check_is_fitted

from airbnb_ml.features.definitions import get_feature_set
from airbnb_ml.features.geographic import GeographicFeatures


class ListingFeatures(TransformerMixin, BaseEstimator):
    """Select allowed columns and apply the fixed no-review interpretation."""

    def __init__(self, feature_set="location"):
        self.feature_set = feature_set

    def _select(self, X):
        if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
            raise ValueError("Listing features require a DataFrame with unique column names")
        spec = get_feature_set(self.feature_set)
        missing = set(spec.columns) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required predictors: {sorted(missing)}")
        result = X.loc[:, list(spec.columns)].copy()
        for column in spec.numeric:
            result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
            if np.isinf(result[column]).any():
                raise ValueError(f"Nonfinite predictor: {column}")
        if "reviews_per_month" in result:
            no_reviews = result.number_of_reviews.eq(0) & result.reviews_per_month.isna()
            result.loc[no_reviews, "reviews_per_month"] = 0.0
        for column in spec.categorical:
            result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
        return result

    def fit(self, X, y=None):
        self._select(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.output_features_ = np.asarray(get_feature_set(self.feature_set).columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "output_features_")
        return self._select(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_features_")
        return self.output_features_.copy()


POLYNOMIAL_COLUMNS = ("latitude", "longitude", "minimum_nights")


def build_preprocessor(feature_set="location", *, scale_numeric=True, polynomial=False) -> Pipeline:
    spec = get_feature_set(feature_set)
    numeric = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale_numeric:
        numeric.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)),
    ])
    expanded = [c for c in POLYNOMIAL_COLUMNS if c in spec.numeric] if polynomial else []
    remaining = [c for c in spec.numeric if c not in expanded]
    branches = [("numeric", Pipeline(numeric), remaining)]
    if expanded:
        # Standardize first for conditioning; do not expand missing flags or OHE.
        branches.extend([
            ("polynomial", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("input_scale", StandardScaler()),
                ("expand", PolynomialFeatures(degree=2, include_bias=False)),
                ("output_scale", StandardScaler()),
            ]), expanded),
            # Fixed flags avoid a zero-width sparse branch when training is complete.
            ("polynomial_missing", MissingIndicator(features="all", sparse=True, error_on_new=False), expanded),
        ])
    if spec.geographic:
        geo_steps = [("derive", GeographicFeatures()),
                     ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
        if scale_numeric:
            geo_steps.append(("scale", StandardScaler()))
        branches.append(("geographic", Pipeline(geo_steps), ["latitude", "longitude"]))
    branches.append(("categorical", categorical, list(spec.categorical)))
    columns = ColumnTransformer(branches, remainder="drop", sparse_threshold=1.0)
    return Pipeline([("features", ListingFeatures(feature_set)), ("columns", columns)])


def to_dense(matrix, *, max_bytes=128 * 1024 * 1024):
    """Check the allocation budget before an estimator-specific dense conversion."""
    required = int(matrix.shape[0]) * int(matrix.shape[1]) * matrix.dtype.itemsize
    if required > max_bytes:
        raise MemoryError(f"Dense matrix requires {required} bytes; budget is {max_bytes}")
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


class DenseTransformer(TransformerMixin, BaseEstimator):
    """Preserve explicit zeros for XGBoost, with the same fit/predict budget."""

    def __init__(self, max_bytes=128 * 1024 * 1024):
        self.max_bytes = max_bytes

    def fit(self, X, y=None):
        required = int(X.shape[0]) * int(X.shape[1]) * X.dtype.itemsize
        if required > self.max_bytes:
            raise MemoryError(f"Dense matrix requires {required} bytes; budget is {self.max_bytes}")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Dense conversion feature count changed")
        return to_dense(X, max_bytes=self.max_bytes)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        return np.asarray(input_features if input_features is not None
                          else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)
