"""Phase 5 gates, metrics, grouped errors, interpretation, rehearsal and single-shot final run."""

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from airbnb_ml.evaluation.errors import add_price_band, grouped_errors
from airbnb_ml.evaluation.interpret import linear_coefficients, raw_permutation_importance
from airbnb_ml.evaluation.metrics import bootstrap_mae_ci, paired_mae_difference, regression_metrics
from airbnb_ml.features.definitions import get_feature_set
from airbnb_ml.models.registry import build_model
from airbnb_ml.preprocessing.heldout import final_evaluation_done, load_frozen_selection
from airbnb_ml.visualization.results import write_result_figures

from test_data_preparation import raw_frame, saved_repository  # noqa: F401


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def freeze(root, recorded, **overrides):
    """Create committed-style Phase 4 evidence and an approved frozen selection."""
    write(root / "reports/phase4/selection.json", {"families": recorded, "freezable": True})
    write(root / "reports/phase4/result.json", {"status": "passed", "stage": "phase4_selection"})
    digest = hashlib.sha256((root / "reports/phase4/result.json").read_bytes()).hexdigest()
    frozen = {"families": recorded, "freezable": True, "team_approved": True, "phase4_result_sha256": digest}
    frozen.update(overrides)
    write(root / "configs/frozen-selection.json", frozen)


def test_frozen_selection_accepts_an_approved_matching_record(tmp_path):
    freeze(tmp_path, {"ridge": {"params": {"alpha": 1.0}}})
    assert "ridge" in load_frozen_selection(tmp_path)["families"]


@pytest.mark.parametrize("overrides", [
    {"team_approved": False}, {"freezable": False}, {"phase4_result_sha256": "0" * 64},
    {"families": {"ridge": {"params": {"alpha": 999.0}}}},       # edited after approval
])
def test_frozen_selection_gates(tmp_path, overrides):
    freeze(tmp_path, {"ridge": {"params": {"alpha": 1.0}}}, **overrides)
    with pytest.raises(ValueError):
        load_frozen_selection(tmp_path)


def test_final_evaluation_done_sees_completed_runs_and_committed_reports(tmp_path):
    write(tmp_path / "artifacts/runs/a/manifest.json", {"stage": "phase5_final_evaluation"})
    write(tmp_path / "artifacts/runs/a/result.json", {"status": "passed"})
    write(tmp_path / "artifacts/runs/b/manifest.json", {"stage": "phase5_final_evaluation"})   # crashed
    write(tmp_path / "artifacts/runs/c/manifest.json", {"stage": "phase5_rehearsal"})
    write(tmp_path / "artifacts/runs/c/result.json", {"status": "passed"})
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["a"]
    write(tmp_path / "reports/phase5/result.json", {"status": "passed"})
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["a", "reports/phase5"]


def test_regression_metrics_hand_computed():
    m = regression_metrics(np.array([10., 20., 30.]), np.array([12., 18., 33.]))
    assert m["mae"] == pytest.approx(7 / 3) and m["rmse"] == pytest.approx(np.sqrt(17 / 3))
    assert m["median_ae"] == 2 and m["r2"] == pytest.approx(1 - 17 / 200)


def test_bootstrap_intervals_are_seeded_and_sensible():
    rng = np.random.default_rng(0)
    y, p = rng.uniform(50, 300, 500), rng.uniform(50, 300, 500)
    low, high = bootstrap_mae_ci(y, p, seed=42)
    assert low < np.mean(np.abs(y - p)) < high and (low, high) == bootstrap_mae_ci(y, p, seed=42)
    assert paired_mae_difference(y, p, p, seed=42) == {"mean": 0.0, "low": 0.0, "high": 0.0}
    better = paired_mae_difference(y, y, p, seed=42)             # perfect predictions vs noise
    assert better["high"] < 0


def test_grouped_errors_and_price_bands():
    frame = pd.DataFrame({"actual": [40., 60., 150., 600.], "predicted": [50., 50., 100., 300.],
                          "room_type": ["a", "a", "b", "b"]})
    g = grouped_errors(frame, "room_type").set_index("room_type")
    assert g.loc["a", "mae"] == 10 and g.loc["b", "mae"] == 175 and g.loc["b", "mean_residual"] == 175
    assert g["rows"].sum() == 4
    assert add_price_band(frame).price_band.astype(str).tolist() == ["0-50", "50-100", "100-200", "500+"]


def test_linear_coefficients_and_permutation_importance(saved_repository):
    _, config, eligible = saved_repository
    fitted = build_model(replace(config, model="ridge"), profile="smoke").fit(eligible, eligible.price)
    coefficients = linear_coefficients(fitted)
    names = fitted.estimator_.regressor_.named_steps["preprocess"].get_feature_names_out()
    assert set(coefficients.feature) == set(names) and coefficients.coefficient.abs().is_monotonic_decreasing
    columns = get_feature_set(config.feature_set).columns
    importance = raw_permutation_importance(fitted, eligible, eligible.price, columns, seed=42, n_repeats=2)
    assert set(importance.feature) == set(columns) and np.isfinite(importance.mean_mae_increase).all()


def test_result_figures_are_written(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    predictions = pd.DataFrame({"model": np.repeat(["ridge", "xgboost"], n // 2), "actual": rng.uniform(30, 400, n),
                                "predicted": rng.uniform(30, 400, n),
                                "neighbourhood_group": rng.choice(["Manhattan", "Brooklyn"], n),
                                "room_type": rng.choice(["Private room", "Entire home/apt"], n)})
    importance = pd.DataFrame({"feature": ["room_type", "latitude"], "mean_mae_increase": [20., 5.], "std": [1., .5]})
    paths = write_result_figures(predictions, importance, tmp_path)
    assert paths == ["figures/predicted_vs_actual.png", "figures/residuals_by_borough.png",
                     "figures/mae_by_room_type.png", "figures/permutation_importance.png"]
    assert all((tmp_path / p).stat().st_size > 1000 for p in paths)
