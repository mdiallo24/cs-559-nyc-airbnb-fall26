"""Deterministic baseline and linear estimators; tuning is a later phase."""

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge


def linear_estimator(name, *, seed, n_jobs):
    if name == "dummy":
        return DummyRegressor(strategy="median")
    if name == "ols":
        return LinearRegression(n_jobs=n_jobs)
    if name in {"ridge", "polynomial_ridge"}:
        return Ridge(alpha=1.0, solver="lsqr", tol=1e-6)
    if name == "lasso":
        return Lasso(alpha=1.0, max_iter=20000, tol=1e-4, selection="cyclic", random_state=seed)
    raise ValueError(f"Unknown linear family: {name}")
