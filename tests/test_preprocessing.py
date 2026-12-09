"""Leakage-sensitive feature/target behavior and the development-only workflow."""

import builtins
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import PredefinedSplit, cross_validate

from airbnb_ml.config import FEATURE_SETS, ExperimentConfig
from airbnb_ml.explore import main as explore_main
from airbnb_ml.features.definitions import FORBIDDEN_FEATURES, get_feature_set
from airbnb_ml.prepare import main as prepare_main
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.preprocessing.pipelines import ListingFeatures, build_preprocessor, to_dense
from airbnb_ml.preprocessing.targets import PriceRegressor, build_regression_pipeline

# Reuse the existing disposable raw-data/Git fixtures, not real project datasets.
from test_data_preparation import raw_frame, saved_repository


@pytest.mark.parametrize("feature_set", sorted(FEATURE_SETS))
@pytest.mark.parametrize("scaled", [True, False])
def test_feature_sets_drop_identifiers_targets_and_preserve_names(raw_frame, feature_set, scaled):
    raw_frame["fold"] = 3
    raw_frame["unrequested_feature"] = 999999
    before = raw_frame.copy(deep=True)
    pipeline = build_preprocessor(feature_set, scale_numeric=scaled)
    transformed = pipeline.fit_transform(raw_frame)
    names = pipeline.get_feature_names_out()
    assert transformed.shape == (len(raw_frame), len(names))
    assert np.isfinite(to_dense(transformed)).all()
    selected = pipeline.named_steps["features"].transform(raw_frame)
    assert selected.columns.tolist() == list(get_feature_set(feature_set).columns)
    assert not set(selected.columns) & FORBIDDEN_FEATURES
    assert set(selected.columns) <= set(raw_frame.columns)
    assert ("scale" in pipeline.named_steps["columns"].named_transformers_["numeric"].named_steps) == scaled
    pd.testing.assert_frame_equal(before, raw_frame)


def test_imputation_scaling_and_categories_learn_only_training_rows(raw_frame):
    train = raw_frame.iloc[:3].copy()
    train["minimum_nights"] = [1., 3., np.nan]
    train["neighbourhood"] = ["A", "B", None]
    validation = raw_frame.iloc[3:5].copy()
    validation["minimum_nights"] = [np.nan, 100000.]
    validation["neighbourhood"] = ["UNSEEN", "UNSEEN"]
    pipeline = build_preprocessor("location").fit(train)
    columns = pipeline.named_steps["columns"]
    numeric = columns.named_transformers_["numeric"]
    assert numeric.named_steps["impute"].statistics_[0] == 2.
    assert numeric.named_steps["scale"].mean_[0] == 2.
    assert numeric.named_steps["scale"].n_samples_seen_ == 3
    transformed = pipeline.transform(validation)
    assert transformed.shape[1] == len(pipeline.get_feature_names_out())
    assert numeric.named_steps["impute"].statistics_[0] == 2.
    encoder = columns.named_transformers_["categorical"].named_steps["encode"]
    assert "UNSEEN" not in encoder.categories_[-1]
    neighbourhood = np.array([n.startswith("categorical__neighbourhood_") and not n.startswith("categorical__neighbourhood_group_")
                               for n in pipeline.get_feature_names_out()])
    assert np.all(to_dense(transformed)[:, neighbourhood] == 0)


def test_only_missing_activity_for_zero_reviews_is_filled_with_zero(raw_frame):
    frame = raw_frame.iloc[:3].copy()
    frame["number_of_reviews"] = [0, 5, np.nan]
    frame["reviews_per_month"] = [np.nan, np.nan, np.nan]
    selected = ListingFeatures("full").fit_transform(frame)
    assert selected.reviews_per_month.iloc[0] == 0
    assert selected.reviews_per_month.iloc[1:].isna().all()


def test_empty_numeric_columns_and_dense_budget(raw_frame):
    raw_frame["minimum_nights"] = np.nan
    pipeline = build_preprocessor("basic", scale_numeric=False)
    matrix = pipeline.fit_transform(raw_frame)
    assert "numeric__minimum_nights" in pipeline.get_feature_names_out()
    assert "numeric__missingindicator_minimum_nights" in pipeline.get_feature_names_out()
    assert np.isfinite(to_dense(matrix)).all()
    with pytest.raises(MemoryError):
        to_dense(sparse.eye(100, format="csr"), max_bytes=100)


@pytest.mark.parametrize("target_transform", ["raw", "log1p"])
def test_target_inversion_and_training_cap_leave_original_targets_unchanged(target_transform):
    X = np.ones((4, 1))
    y = np.array([1., 3., 5., 1000.])
    original = y.copy()
    estimator = PriceRegressor(DummyRegressor(), target_transform=target_transform, cap_quantile=.5).fit(X, y)
    capped = np.minimum(y, 4.)
    expected = capped.mean() if target_transform == "raw" else np.expm1(np.log1p(capped).mean())
    assert estimator.cap_threshold_ == 4.
    np.testing.assert_allclose(estimator.predict(X), expected)
    np.testing.assert_array_equal(y, original)
    raw = PriceRegressor(DummyRegressor()).fit(X, y)
    assert raw.cap_threshold_ is None
    np.testing.assert_allclose(raw.predict(X), y.mean())


def test_cross_validation_caps_each_training_fold_and_scores_original_dollars():
    X = np.ones((4, 1))
    y = np.array([10., 20., 100., 1000.])
    cv = PredefinedSplit([0, 0, 1, 1])
    original = PriceRegressor(DummyRegressor(), target_transform="log1p", cap_quantile=.99)
    result = cross_validate(original, X, y, cv=cv, scoring="neg_mean_absolute_error", return_estimator=True)
    assert not hasattr(original, "estimator_")
    for index, (training, validation) in enumerate(cv.split()):
        fitted = result["estimator"][index]
        assert fitted.cap_threshold_ == np.quantile(y[training], .99)
        expected = -np.abs(y[validation] - fitted.predict(X[validation])).mean()
        assert result["test_score"][index] == pytest.approx(expected)


def test_prediction_floor_and_invalid_training_targets():
    X = np.ones((3, 1))
    model = PriceRegressor(DummyRegressor(strategy="constant", constant=-5)).fit(X, [1, 2, 3])
    np.testing.assert_array_equal(model.predict(X), np.zeros(3))
    for target in ([1, 0, 3], [1, np.inf, 3], [1, np.nan, 3], [[1], [2], [3]]):
        with pytest.raises(ValueError):
            PriceRegressor(DummyRegressor()).fit(X, target)


def test_composed_pipeline_clones_and_serializes(saved_repository, tmp_path):
    _, config, raw_frame = saved_repository
    config = replace(config, feature_set="full", target_transform="log1p", outlier_policy="train_quantile_cap", outlier_quantile=.99)
    model = build_regression_pipeline(DummyRegressor(strategy="median"), config)
    assert "regressor__model__strategy" in model.get_params(deep=True)
    fitted = clone(model).fit(raw_frame, raw_frame.price)
    assert not hasattr(model, "estimator_")
    path = tmp_path / "roundtrip.joblib"
    joblib.dump(fitted, path)
    np.testing.assert_allclose(joblib.load(path).predict(raw_frame), fitted.predict(raw_frame))
    with pytest.raises(ValueError, match="median reference"):
        build_regression_pipeline(DummyRegressor(strategy="median"), replace(config, model="dummy"))


def test_phase2_loader_rejects_unprepared_or_changed_inputs(saved_repository, monkeypatch):
    root, config, _ = saved_repository
    with pytest.raises(ValueError, match="Phase 1"):
        load_development(root, config)
    monkeypatch.chdir(root)
    assert prepare_main(["--run-id", "prepare-test"]) == 0
    path = root / "artifacts/runs/prepare-test/prepared_config.json"
    prepared = ExperimentConfig.load(path, root)
    csv = root / "artifacts/runs/prepare-test/data/splits/development.csv"
    with csv.open("a") as stream:
        stream.write("corruption\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_development(root, prepared)


def test_full_phase2_workflow_never_opens_test_data(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--run-id", "prepare-test"]) == 0
    config_path = root / "artifacts/runs/prepare-test/prepared_config.json"
    original_builtin, original_path = builtins.open, Path.open

    def guard_builtin(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name == "test.csv":
            raise AssertionError("Phase 2 attempted to open test data")
        return original_builtin(file, *args, **kwargs)

    def guard_path(path, *args, **kwargs):
        if path.name == "test.csv":
            raise AssertionError("Phase 2 attempted to open test data")
        return original_path(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guard_builtin)
    monkeypatch.setattr(Path, "open", guard_path)
    assert explore_main(["--config", str(config_path), "--run-id", "phase2-test"]) == 0
    directory = root / "artifacts/runs/phase2-test"
    result = json.loads((directory / "result.json").read_text())
    assert result["fold_preprocessing_checks"] == 10 * len(FEATURE_SETS)
    assert not result["test_targets_read"] and not result["test_features_read"]
    assert not result["airbnb_models_trained"]
    assert len(list((directory / "figures").glob("*.png"))) == 4
    with pytest.raises(SystemExit) as error:
        explore_main(["--config", str(config_path), "--run-id", "phase2-test"])
    assert error.value.code == 2
