"""Nine-family prediction contracts, polynomial scope, and smoke failure paths."""

import builtins
from dataclasses import replace
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning

from airbnb_ml.config import FEATURE_SETS, MODELS
from airbnb_ml.models.registry import MODEL_ORDER, build_model, json_parameters
from airbnb_ml.prepare import main as prepare_main
from airbnb_ml.preprocessing.pipelines import DenseTransformer, POLYNOMIAL_COLUMNS, build_preprocessor
from airbnb_ml.smoke import main as smoke_main
from airbnb_ml.training.smoke import run_smoke, smoke_partitions

from test_data_preparation import raw_frame, saved_repository


CASES = [(family, target) for family in MODEL_ORDER for target in (("raw",) if family == "dummy" else ("raw", "log1p"))]


@pytest.mark.parametrize(("family", "target"), CASES)
def test_every_family_raw_log_fit_clone_and_reload(saved_repository, tmp_path, family, target):
    _, config, eligible = saved_repository
    config = replace(config, model=family, target_transform=target)
    training, validation = eligible.iloc[:-8], eligible.iloc[-8:]
    model = build_model(config, profile="smoke")
    fitted = model.fit(training, training.price)
    prediction = fitted.predict(validation)
    assert prediction.shape == (len(validation),) and np.isfinite(prediction).all()
    assert (prediction >= 0).all()
    repeated = clone(model).fit(training, training.price).predict(validation)
    np.testing.assert_allclose(prediction, repeated, rtol=1e-8, atol=1e-8)
    path = tmp_path / "new-model.joblib"
    joblib.dump(fitted, path)
    np.testing.assert_allclose(joblib.load(path).predict(validation), prediction, rtol=1e-10, atol=1e-10)
    if family == "dummy":
        np.testing.assert_allclose(prediction, np.median(training.price), rtol=0, atol=1e-10)
    assert "regressor__model__" in " ".join(model.get_params(deep=True))


@pytest.mark.parametrize("feature_set", sorted(FEATURE_SETS))
def test_polynomials_expand_only_selected_numerics(raw_frame, feature_set):
    # Include training missing values to exercise independent unexpanded flags.
    raw_frame.loc[0, "minimum_nights"] = np.nan
    preprocessor = build_preprocessor(feature_set, polynomial=True).fit(raw_frame)
    columns = preprocessor.named_steps["columns"]
    expand = columns.named_transformers_["polynomial"].named_steps["expand"]
    selected = [c for c in POLYNOMIAL_COLUMNS if c in preprocessor.named_steps["features"].output_features_]
    assert expand.n_features_in_ == len(selected)
    assert expand.n_output_features_ == (2 if feature_set == "basic" else 9)
    assert expand.powers_.sum(axis=1).max() == 2
    names = preprocessor.get_feature_names_out().tolist()
    poly_names = [name for name in names if name.startswith("polynomial__")]
    assert len(poly_names) == expand.n_output_features_
    assert not any("neighbourhood" in name or "calculated_host" in name for name in poly_names)
    assert "polynomial_missing__missingindicator_minimum_nights" in names
    assert "numeric__calculated_host_listings_count" in names


def test_dense_conversion_preserves_zeros_and_checks_both_fit_and_predict():
    matrix = sparse.csr_matrix([[0., 1.], [1., 0.]])
    adapter = DenseTransformer(max_bytes=64).fit(matrix)
    np.testing.assert_array_equal(adapter.transform(matrix), matrix.toarray())
    assert adapter.get_feature_names_out(["a", "b"]).tolist() == ["a", "b"]
    with pytest.raises(MemoryError):
        DenseTransformer(max_bytes=1).fit(matrix)
    with pytest.raises(MemoryError):
        adapter.transform(sparse.csr_matrix(np.ones((100, 2))))
    with pytest.raises(ValueError, match="feature count"):
        adapter.transform(sparse.eye(3))


def test_polynomial_sparse_layout_when_expanded_inputs_have_no_missing_values(raw_frame):
    preprocessor = build_preprocessor("location", polynomial=True)
    transformed = preprocessor.fit_transform(raw_frame)
    assert sparse.issparse(transformed)
    assert np.isfinite(transformed.data).all()
    assert transformed.shape[1] == len(preprocessor.get_feature_names_out())
    names = preprocessor.get_feature_names_out()
    flags = np.array([name.startswith("polynomial_missing__") for name in names])
    assert flags.sum() == 3
    assert np.count_nonzero(transformed[:, flags].toarray()) == 0


def test_registry_profiles_parameters_and_xgboost_policy(saved_repository):
    _, config, _ = saved_repository
    assert set(MODEL_ORDER) == set(MODELS)
    for family in ("random_forest", "gradient_boosting", "xgboost"):
        effective = replace(config, model=family)
        small = build_model(effective, profile="smoke").regressor.named_steps["model"]
        standard = build_model(effective).regressor.named_steps["model"]
        assert small.n_estimators == 32 < standard.n_estimators
        assert small.random_state == config.seed
    xgb = build_model(replace(config, model="xgboost"))
    params = xgb.regressor.named_steps["model"].get_params()
    assert params["objective"] == "reg:squarederror" and params["device"] == "cpu"
    assert params["n_jobs"] == config.n_jobs and params.get("early_stopping_rounds") is None
    assert "dense" in xgb.regressor.named_steps


def test_unknown_profiles_and_illegal_baselines_fail(saved_repository):
    _, config, _ = saved_repository
    for bad in (replace(config, model="unknown"), replace(config, model="dummy", target_transform="log1p")):
        with pytest.raises(ValueError):
            build_model(bad)
    with pytest.raises(ValueError):
        build_model(config, profile="typo")


def test_smoke_membership_is_shared_seeded_and_uses_saved_fold(saved_repository):
    root, config, _ = saved_repository
    development = pd.read_csv(root / "data/splits/development.csv")
    train, validation = smoke_partitions(development, seed=config.seed, training_rows=12, validation_rows=6)
    train2, validation2 = smoke_partitions(development, seed=config.seed, training_rows=12, validation_rows=6)
    pd.testing.assert_frame_equal(train, train2)
    pd.testing.assert_frame_equal(validation, validation2)
    assert set(train.id).isdisjoint(validation.id)
    assert train.fold.ne(0).all() and validation.fold.eq(0).all()
    with pytest.raises(ValueError):
        smoke_partitions(development, seed=42, fold=5)


def test_parameter_records_are_strict_json():
    record = json_parameters({"missing": np.nan, "scalar": np.int64(2), "none": None})
    assert record == {"missing": "NaN", "scalar": 2, "none": None}
    json.dumps(record, allow_nan=False)


def test_smoke_cli_all_cases_never_reads_heldout_data(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--run-id", "phase1-test"]) == 0
    config = root / "artifacts/runs/phase1-test/prepared_config.json"
    original_builtin, original_path = builtins.open, Path.open

    def guard_builtin(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name == "test.csv":
            raise AssertionError("Smoke workflow opened held-out data")
        return original_builtin(file, *args, **kwargs)

    def guard_path(path, *args, **kwargs):
        if path.name == "test.csv":
            raise AssertionError("Smoke workflow opened held-out data")
        return original_path(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guard_builtin)
    monkeypatch.setattr(Path, "open", guard_path)
    arguments = ["--config", str(config), "--run-id", "phase3-test", "--training-rows", "24", "--validation-rows", "6"]
    assert smoke_main(arguments) == 0
    run = root / "artifacts/runs/phase3-test"
    result = json.loads((run / "result.json").read_text())
    assert result["passed_cases"] == result["cases"] == 17 and result["model_families"] == 9
    assert not result["test_targets_read"] and not result["test_features_read"]
    assert not result["hyperparameters_tuned"] and not result["full_cv_performed"]
    members = pd.read_csv(run / "smoke_membership.csv")
    assert members.id.is_unique
    with pytest.raises(SystemExit) as error:
        smoke_main(arguments)
    assert error.value.code == 2


class WarningRegressor(DummyRegressor):
    def fit(self, X, y, sample_weight=None):
        warnings.warn("injected convergence issue", ConvergenceWarning)
        return super().fit(X, y, sample_weight=sample_weight)


@pytest.mark.parametrize("failure", ["fit_error", "convergence_warning"])
def test_smoke_records_failures_instead_of_dropping_cases(saved_repository, monkeypatch, tmp_path, failure):
    import airbnb_ml.training.smoke as workflow
    root, config, _ = saved_repository
    development = pd.read_csv(root / "data/splits/development.csv")
    real_factory = workflow.build_model

    def factory(effective, **kwargs):
        if failure == "fit_error":
            raise RuntimeError("injected fit failure")
        estimator = real_factory(effective, **kwargs)
        estimator.regressor.set_params(model=WarningRegressor())
        return estimator

    monkeypatch.setattr(workflow, "MODEL_ORDER", ("ridge",))
    monkeypatch.setattr(workflow, "build_model", factory)
    directory = tmp_path / failure
    directory.mkdir()
    records = run_smoke(development, config, directory, training_rows=12, validation_rows=6)
    assert len(records) == 2 and all(record["status"] == "failed" for record in records)
    assert all("error" in record for record in records)
    if failure == "convergence_warning":
        assert all(record["convergence_warnings"] > 0 for record in records)
    assert len(list((directory / "cases").glob("*/warnings.json"))) == 2
