"""Phase 5 gates, metrics, grouped errors, interpretation, rehearsal and single-shot final run."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import pytest

import airbnb_ml.evaluate as evaluate_module
from airbnb_ml.config import ExperimentConfig
from airbnb_ml.evaluate import main as evaluate_main
from airbnb_ml.evaluation.errors import add_price_band, grouped_errors
from airbnb_ml.evaluation.interpret import linear_coefficients, raw_permutation_importance
from airbnb_ml.evaluation.metrics import bootstrap_mae_ci, paired_mae_difference, regression_metrics
from airbnb_ml.features.definitions import LINEAR_MODELS, get_feature_set
from airbnb_ml.models.registry import build_model
from airbnb_ml.prepare import main as prepare_main
from airbnb_ml.preprocessing.pipelines import build_preprocessor
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.preprocessing.data_audit import DataValidationError
from airbnb_ml.preprocessing.heldout import final_evaluation_done, load_frozen_selection, load_test
from airbnb_ml.provenance import sha256
from airbnb_ml.select import main as select_main
from airbnb_ml.tune import main as tune_main
from airbnb_ml.visualization.results import write_result_figures

from test_data_preparation import raw_frame, saved_repository  # noqa: F401


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def freeze(root, recorded, *, evidence_families=None, selection_freezable=True, result_freezable=True,
           status="passed", stage="phase4_selection", **overrides):
    """Create consistent committed-style Phase 4 evidence and an approved frozen selection."""
    selection = root / "reports/phase4/selection.json"
    write(selection, {"families": recorded if evidence_families is None else evidence_families,
                      "freezable": selection_freezable})
    write(root / "reports/phase4/result.json", {
        "status": status, "stage": stage, "freezable": result_freezable,
        "outputs_sha256": {"selection.json": hashlib.sha256(selection.read_bytes()).hexdigest()}})
    digest = hashlib.sha256((root / "reports/phase4/result.json").read_bytes()).hexdigest()
    frozen = {"families": recorded, "freezable": True, "team_approved": True, "phase4_result_sha256": digest}
    frozen.update(overrides)
    write(root / "configs/frozen-selection.json", frozen)


RIDGE = {"ridge": {"params": {"alpha": 1.0}}}


def test_frozen_selection_accepts_an_approved_matching_record(tmp_path):
    freeze(tmp_path, RIDGE)
    assert "ridge" in load_frozen_selection(tmp_path)["families"]


@pytest.mark.parametrize("overrides, message", [
    ({"team_approved": False}, "not team-approved"),
    ({"freezable": False}, "not marked freezable"),
    ({"phase4_result_sha256": "0" * 64}, "result.json does not match the frozen selection"),
    ({"families": {"ridge": {"params": {"alpha": 999.0}}}}, "Frozen configurations differ"),   # edited after approval
])
def test_frozen_selection_gates(tmp_path, overrides, message):
    freeze(tmp_path, RIDGE, **overrides)
    with pytest.raises(ValueError, match=message):
        load_frozen_selection(tmp_path)


def test_frozen_selection_rejects_empty_families(tmp_path):
    freeze(tmp_path, {})
    with pytest.raises(ValueError, match="no model families"):
        load_frozen_selection(tmp_path)


def test_frozen_selection_rejects_missing_families(tmp_path):
    freeze(tmp_path, RIDGE)
    for path in ("configs/frozen-selection.json", "reports/phase4/selection.json"):
        payload = json.loads((tmp_path / path).read_text())
        del payload["families"]
        write(tmp_path / path, payload)
    result = json.loads((tmp_path / "reports/phase4/result.json").read_text())
    result["outputs_sha256"]["selection.json"] = hashlib.sha256(
        (tmp_path / "reports/phase4/selection.json").read_bytes()).hexdigest()
    write(tmp_path / "reports/phase4/result.json", result)
    frozen = json.loads((tmp_path / "configs/frozen-selection.json").read_text())
    frozen["phase4_result_sha256"] = hashlib.sha256((tmp_path / "reports/phase4/result.json").read_bytes()).hexdigest()
    write(tmp_path / "configs/frozen-selection.json", frozen)
    with pytest.raises(ValueError, match="no model families"):
        load_frozen_selection(tmp_path)


def test_frozen_selection_needs_the_recorded_selection_file(tmp_path):
    freeze(tmp_path, RIDGE)
    (tmp_path / "reports/phase4/selection.json").unlink()
    with pytest.raises(ValueError, match="selection.json is missing"):
        load_frozen_selection(tmp_path)


def test_frozen_selection_detects_an_edited_recorded_selection(tmp_path):
    freeze(tmp_path, RIDGE)
    edited = {"ridge": {"params": {"alpha": 999.0}}}              # consistent edit of both copies
    write(tmp_path / "reports/phase4/selection.json", {"families": edited, "freezable": True})
    frozen = json.loads((tmp_path / "configs/frozen-selection.json").read_text())
    write(tmp_path / "configs/frozen-selection.json", {**frozen, "families": edited})
    with pytest.raises(ValueError, match="selection.json does not match the recorded Phase 4 result"):
        load_frozen_selection(tmp_path)


@pytest.mark.parametrize("knobs, message", [
    ({"selection_freezable": False}, "selection.json is not freezable"),     # result.json says True
    ({"result_freezable": False}, "result.json is not freezable"),           # selection.json says True
])
def test_frozen_selection_needs_freezable_evidence_not_just_a_freezable_flag(tmp_path, knobs, message):
    freeze(tmp_path, RIDGE, **knobs)                              # frozen file still claims freezable
    with pytest.raises(ValueError, match=message):
        load_frozen_selection(tmp_path)


@pytest.mark.parametrize("evidence, message", [
    ({"status": "failed"}, "status is not 'passed'"), ({"stage": "phase4_tuning"}, "stage is not 'phase4_selection'")])
def test_frozen_selection_needs_a_passed_phase4_result(tmp_path, evidence, message):
    freeze(tmp_path, RIDGE, **evidence)
    with pytest.raises(ValueError, match=message):
        load_frozen_selection(tmp_path)


def test_frozen_selection_needs_the_frozen_file(tmp_path):
    with pytest.raises(ValueError, match="frozen-selection.json is missing"):
        load_frozen_selection(tmp_path)


def test_frozen_selection_needs_the_phase4_result_file(tmp_path):
    freeze(tmp_path, RIDGE)
    (tmp_path / "reports/phase4/result.json").unlink()
    with pytest.raises(ValueError, match="result.json is missing"):
        load_frozen_selection(tmp_path)


@pytest.mark.parametrize("target", ["frozen", "result"])
def test_frozen_selection_rejects_files_that_are_not_json_objects(tmp_path, target):
    freeze(tmp_path, RIDGE)
    if target == "frozen":
        path = tmp_path / "configs/frozen-selection.json"
    else:                                                          # keep the digest consistent so the shape check is reached
        path = tmp_path / "reports/phase4/result.json"
    path.write_text("[1, 2]")
    if target == "result":
        frozen = json.loads((tmp_path / "configs/frozen-selection.json").read_text())
        frozen["phase4_result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(tmp_path / "configs/frozen-selection.json", frozen)
    with pytest.raises(ValueError, match="must hold a JSON object"):
        load_frozen_selection(tmp_path)


def test_frozen_selection_rejects_outputs_sha256_that_is_not_an_object(tmp_path):
    freeze(tmp_path, RIDGE)
    result_path = tmp_path / "reports/phase4/result.json"
    write(result_path, {**json.loads(result_path.read_text()), "outputs_sha256": ["selection.json"]})
    frozen = json.loads((tmp_path / "configs/frozen-selection.json").read_text())
    write(tmp_path / "configs/frozen-selection.json",
          {**frozen, "phase4_result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="outputs_sha256 must be an object"):
        load_frozen_selection(tmp_path)


def test_final_evaluation_done_sees_completed_runs_and_committed_reports(tmp_path):
    write(tmp_path / "artifacts/runs/a/manifest.json", {"stage": "phase5_final_evaluation"})
    write(tmp_path / "artifacts/runs/a/result.json", {"status": "passed"})
    write(tmp_path / "artifacts/runs/b/manifest.json", {"stage": "phase5_final_evaluation"})   # crashed before results
    write(tmp_path / "artifacts/runs/c/manifest.json", {"stage": "phase5_rehearsal"})
    write(tmp_path / "artifacts/runs/c/result.json", {"status": "passed"})
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["a"]
    write(tmp_path / "reports/phase5/result.json", {"status": "passed"})
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["a", "reports/phase5"]


def test_final_evaluation_done_finds_a_final_run_written_under_another_output_directory(tmp_path):
    write(tmp_path / "artifacts/runs/other/run7/manifest.json", {"stage": "phase5_final_evaluation"})
    write(tmp_path / "artifacts/runs/other/run7/result.json", {"status": "passed"})
    write(tmp_path / "artifacts/runs/other/rehearsal/manifest.json", {"stage": "phase5_rehearsal"})
    write(tmp_path / "elsewhere/late/manifest.json", {"stage": "phase5_final_evaluation"})
    write(tmp_path / "elsewhere/late/metrics.csv", {})
    assert final_evaluation_done(tmp_path, "artifacts/runs/unrelated") == ["other/run7"]
    assert final_evaluation_done(tmp_path, "elsewhere") == ["other/run7", "late"]


@pytest.mark.parametrize("name", ["metrics.csv", "predictions.csv"])
def test_final_evaluation_done_counts_a_run_that_crashed_after_producing_results(tmp_path, name):
    write(tmp_path / "artifacts/runs/x/manifest.json", {"stage": "phase5_final_evaluation"})
    (tmp_path / "artifacts/runs/x" / name).write_text("model,mae\n")
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["x"]


def test_final_evaluation_done_rejects_a_corrupt_manifest(tmp_path):
    (tmp_path / "artifacts/runs/bad").mkdir(parents=True)
    (tmp_path / "artifacts/runs/bad/manifest.json").write_text("{not json")
    with pytest.raises(ValueError, match="bad") as error:
        final_evaluation_done(tmp_path, "artifacts/runs")
    assert type(error.value) is ValueError


def test_final_evaluation_done_rejects_a_manifest_that_is_not_an_object(tmp_path):
    (tmp_path / "artifacts/runs/listy").mkdir(parents=True)
    (tmp_path / "artifacts/runs/listy/manifest.json").write_text("[1]")
    with pytest.raises(ValueError, match="listy") as error:
        final_evaluation_done(tmp_path, "artifacts/runs")
    assert type(error.value) is ValueError


def test_final_evaluation_done_rejects_a_manifest_that_is_not_utf8(tmp_path):
    (tmp_path / "artifacts/runs/latin").mkdir(parents=True)
    (tmp_path / "artifacts/runs/latin/manifest.json").write_bytes(b'{"stage": "caf\xe9"}')
    with pytest.raises(ValueError, match="latin") as error:
        final_evaluation_done(tmp_path, "artifacts/runs")
    assert type(error.value) is ValueError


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


def clustered_errors(groups=10, size=40):
    """Absolute error is constant inside a group (one host, one error level)."""
    levels = np.linspace(1.0, 40.0, groups)
    host = np.repeat(np.arange(groups), size)
    y = np.full(groups * size, 100.0)
    return y, y + levels[host], host


def test_cluster_bootstrap_with_singleton_groups_is_a_valid_interval():
    rng = np.random.default_rng(1)
    y, p = rng.uniform(50, 300, 300), rng.uniform(50, 300, 300)
    low, high = bootstrap_mae_ci(y, p, seed=5, groups=np.arange(300))
    assert low < np.mean(np.abs(y - p)) < high
    assert (low, high) == pytest.approx(bootstrap_mae_ci(y, p, seed=5), rel=0.2)   # same population, different draws
    diff = paired_mae_difference(y, p, p[::-1], seed=5, groups=np.arange(300))
    assert diff["low"] < diff["mean"] < diff["high"]


def test_cluster_bootstrap_is_wider_when_errors_are_clustered_by_group():
    y, p, host = clustered_errors()
    row_low, row_high = bootstrap_mae_ci(y, p, seed=3)
    low, high = bootstrap_mae_ci(y, p, seed=3, groups=host)
    assert high - low > 3 * (row_high - row_low)
    assert low < np.mean(np.abs(y - p)) < high
    reference = np.full_like(p, 100.0 + 20.0)
    row = paired_mae_difference(y, p, reference, seed=3)
    clustered = paired_mae_difference(y, p, reference, seed=3, groups=host)
    assert clustered["mean"] == row["mean"] and clustered["high"] - clustered["low"] > row["high"] - row["low"]


def test_cluster_bootstrap_is_reproducible_and_does_not_mutate_inputs():
    y, p, host = clustered_errors()
    host_labels = host.astype(object)
    before = (y.copy(), p.copy(), host_labels.copy())
    first = bootstrap_mae_ci(y, p, seed=9, groups=host_labels)
    assert first == bootstrap_mae_ci(y, p, seed=9, groups=host_labels)
    assert first != bootstrap_mae_ci(y, p, seed=10, groups=host_labels)
    paired = paired_mae_difference(y, p, p + 1, seed=9, groups=host_labels)
    assert paired == paired_mae_difference(y, p, p + 1, seed=9, groups=host_labels)
    for after, original in zip((y, p, host_labels), before):
        np.testing.assert_array_equal(after, original)
    assert bootstrap_mae_ci(y, p, seed=9, groups=None) == bootstrap_mae_ci(y, p, seed=9)   # None keeps the row-level default


def test_grouped_errors_and_price_bands():
    frame = pd.DataFrame({"actual": [40., 60., 150., 600.], "predicted": [50., 50., 100., 300.],
                          "room_type": ["a", "a", "b", "b"]})
    g = grouped_errors(frame, "room_type").set_index("room_type")
    assert g.loc["a", "mae"] == 10 and g.loc["b", "mae"] == 175 and g.loc["b", "mean_residual"] == 175
    assert g["rows"].sum() == 4
    assert add_price_band(frame).price_band.astype(str).tolist() == ["0-50", "50-100", "100-200", "500+"]
    edges = pd.DataFrame({"actual": [50., 100., 200., 500.], "predicted": 0.})
    assert add_price_band(edges).price_band.astype(str).tolist() == ["50-100", "100-200", "200-500", "500+"]


def test_linear_coefficients_and_permutation_importance(saved_repository):
    _, config, eligible = saved_repository
    fitted = build_model(replace(config, model="ridge"), profile="smoke").fit(eligible, eligible.price)
    coefficients = linear_coefficients(fitted)
    names = fitted.estimator_.regressor_.named_steps["preprocess"].get_feature_names_out()
    assert set(coefficients.feature) == set(names) and coefficients.coefficient.abs().is_monotonic_decreasing
    columns = get_feature_set(config.feature_set).columns
    importance = raw_permutation_importance(fitted, eligible, eligible.price, columns, seed=42, n_repeats=2)
    assert set(importance.feature) == set(columns) and np.isfinite(importance.mean_mae_increase).all()


def test_permutation_importance_tracks_the_real_signal_and_is_reproducible(saved_repository):
    _, config, _ = saved_repository
    rng = np.random.default_rng(3)
    n = 250
    rooms = rng.choice(["Entire home/apt", "Private room"], n)
    frame = pd.DataFrame({
        "id": np.arange(1, n + 1), "name": "x", "host_id": rng.integers(1, 80, n), "host_name": "h",
        "neighbourhood_group": "Manhattan", "neighbourhood": "A",
        "latitude": 40.75, "longitude": -73.98, "room_type": rooms,
        "price": np.round(np.exp(4.0 + 1.2 * (rooms == "Entire home/apt") + rng.normal(0, .1, n))) + 1,
        "minimum_nights": rng.integers(1, 30, n), "number_of_reviews": rng.integers(0, 50, n),
        "last_review": None, "reviews_per_month": rng.uniform(0, 3, n),
        "calculated_host_listings_count": rng.integers(1, 5, n), "availability_365": rng.integers(0, 365, n),
        "fold": np.arange(n) % 5,
    })
    fitted = build_model(replace(config, model="ridge", target_transform="log1p"), profile="smoke").fit(frame, frame.price)
    columns = get_feature_set(config.feature_set).columns
    assert {"room_type", "minimum_nights"} <= set(columns)
    before = frame.copy()
    first = raw_permutation_importance(fitted, frame, frame.price, columns, seed=7, n_repeats=3)
    second = raw_permutation_importance(fitted, frame, frame.price, columns, seed=7, n_repeats=3)
    by_feature = first.set_index("feature").mean_mae_increase
    assert by_feature["room_type"] > by_feature["minimum_nights"]
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(frame, before)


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


@pytest.fixture
def tuned_repository(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--config", "configs/default.json", "--run-id", "p1"]) == 0
    prepared = "artifacts/runs/p1/prepared_config.json"
    assert tune_main(["--config", prepared, "--profile", "quick", "--run-id", "p4", "--families", "dummy", "ridge"]) == 0
    assert select_main(["--config", prepared, "--runs", "p4", "--run-id", "p4s", "--rehearsal"]) == 0
    return root, prepared


def test_rehearsal_runs_the_whole_pipeline_without_the_test_partition(tuned_repository, monkeypatch):
    root, prepared = tuned_repository

    def forbidden(*args, **kwargs):
        raise AssertionError("Rehearsal opened the held-out partition")

    monkeypatch.setattr(evaluate_module, "load_test", forbidden)
    assert evaluate_main(["--config", prepared, "--run-id", "r1", "--rehearsal", "--quick",
                          "--selection", "artifacts/runs/p4s/selection.json"]) == 0
    run = root / "artifacts/runs/r1"
    result = json.loads((run / "result.json").read_text())
    assert result["stage"] == "phase5_rehearsal" and result["heldout"] == "development fold 0"
    metrics = pd.read_csv(run / "metrics.csv")
    assert set(metrics.model) == {"dummy", "ridge"} and np.isfinite(metrics.mae).all()
    assert "host-clustered" in result["interval_method"] and "host_id" in pd.read_csv(run / "predictions.csv")
    assert (metrics.mae_ci_low <= metrics.mae).all() and (metrics.mae <= metrics.mae_ci_high).all()
    for name in ("paired_differences.csv", "errors_by_room_type.csv", "errors_by_price_band.csv",
                 "predictions.csv", "models/ridge.joblib", "figures/predicted_vs_actual.png"):
        assert (run / name).exists(), name
    # Rehearsals never count as the final evaluation and can be repeated.
    assert evaluate_main(["--config", prepared, "--run-id", "r2", "--rehearsal", "--quick",
                          "--selection", "artifacts/runs/p4s/selection.json"]) == 0


def test_final_evaluation_needs_an_approved_selection_and_runs_once(tuned_repository):
    root, prepared = tuned_repository
    with pytest.raises(SystemExit) as stop:                       # nothing frozen yet
        evaluate_main(["--config", prepared, "--run-id", "f0"])
    assert stop.value.code == 2 and not (root / "artifacts/runs/f0").exists()

    families = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())["families"]
    freeze(root, families)
    assert evaluate_main(["--config", prepared, "--run-id", "f1"]) == 0
    result = json.loads((root / "artifacts/runs/f1/result.json").read_text())
    assert result["stage"] == "phase5_final_evaluation" and result["heldout"] == "test partition"
    assert result["test_set_status"] == "previously_evaluated"
    predictions = pd.read_csv(root / "artifacts/runs/f1/predictions.csv")
    test_ids = set(pd.read_csv(root / "artifacts/runs/p1/data/splits/test.csv").id)
    assert set(predictions.id) == test_ids

    with pytest.raises(SystemExit) as again:                      # single shot
        evaluate_main(["--config", prepared, "--run-id", "f2"])
    assert again.value.code == 2


def test_rehearsal_flags_cannot_be_mixed_into_a_final_run(tuned_repository):
    _, prepared = tuned_repository
    for bad in (["--quick"], ["--selection", "artifacts/runs/p4s/selection.json"], ["--rehearsal"]):
        with pytest.raises(SystemExit) as stop:
            evaluate_main(["--config", prepared, *bad])
        assert stop.value.code == 2


def run_dirs(root):
    return sorted(p.name for p in (root / "artifacts/runs").iterdir())


def tamper(entries, kind):
    entries = json.loads(json.dumps(entries))
    if kind == "missing_params":
        del entries["ridge"]["params"]
    elif kind == "missing_feature_set":
        del entries["ridge"]["feature_set"]
    elif kind == "unknown_family":
        entries["not_a_model"] = entries["ridge"]
    elif kind == "entry_not_object":
        entries["ridge"] = "alpha=1"
    return entries


MALFORMED = [("missing_params", "ridge is missing.*params"), ("missing_feature_set", "ridge is missing.*feature_set"),
             ("unknown_family", "unknown model families.*not_a_model"), ("entry_not_object", "ridge must be an object")]


@pytest.mark.parametrize("kind, message", MALFORMED)
def test_rehearsal_refuses_a_malformed_selection_before_creating_a_run(tuned_repository, capsys, kind, message):
    root, prepared = tuned_repository
    before = run_dirs(root)
    selection = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())
    selection["families"] = tamper(selection["families"], kind)
    write(root / "bad-selection.json", selection)
    with pytest.raises(SystemExit) as stop:
        evaluate_main(["--config", prepared, "--run-id", "bad", "--rehearsal", "--quick",
                       "--selection", "bad-selection.json"])
    assert stop.value.code == 2
    assert re.search(message, capsys.readouterr().err)
    assert run_dirs(root) == before


@pytest.mark.parametrize("kind, message", MALFORMED)
def test_final_run_refuses_a_malformed_frozen_selection_before_the_test_set_is_read(
        tuned_repository, monkeypatch, capsys, kind, message):
    root, prepared = tuned_repository

    def forbidden(*args, **kwargs):
        raise AssertionError("The held-out partition was opened")

    monkeypatch.setattr(evaluate_module, "load_test", forbidden)
    families = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())["families"]
    freeze(root, tamper(families, kind))                          # internally consistent, so only the shape is wrong
    before = run_dirs(root)
    with pytest.raises(SystemExit) as stop:
        evaluate_main(["--config", prepared, "--run-id", "bad"])
    assert stop.value.code == 2
    assert re.search(message, capsys.readouterr().err)
    assert run_dirs(root) == before


def test_final_run_fits_all_development_rows_with_the_frozen_configuration(tuned_repository, monkeypatch):
    root, prepared = tuned_repository
    families = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())["families"]
    families["ridge"] = {**families["ridge"], "params": {"alpha": 123.0}, "feature_set": "geo",
                         "target_transform": "raw"}               # distinctive values the run must honour
    freeze(root, families)
    profiles, real = [], evaluate_module.build_model
    monkeypatch.setattr(evaluate_module, "build_model",
                        lambda case, *, profile: profiles.append(profile) or real(case, profile=profile))
    assert evaluate_main(["--config", prepared, "--run-id", "f1"]) == 0
    run = root / "artifacts/runs/f1"
    assert profiles == ["standard"] * (2 * len(families))      # once to validate, once to fit
    config = ExperimentConfig.load(Path(prepared), root)
    development, _ = load_development(root, config)
    result = json.loads((run / "result.json").read_text())
    assert result["training_rows"] == len(development) and result["heldout_rows"] > 0
    metrics = pd.read_csv(run / "metrics.csv").set_index("model")
    for family, entry in families.items():
        fitted = joblib.load(run / "models" / f"{family}.joblib")
        assert fitted.training_rows_ == len(development)           # every development row, no fold held out
        assert fitted.target_transform == entry["target_transform"] == metrics.loc[family, "target_transform"]
        assert metrics.loc[family, "feature_set"] == entry["feature_set"]
        used = fitted.estimator_.regressor_.named_steps["preprocess"].get_feature_names_out()
        expected = build_preprocessor(entry["feature_set"], scale_numeric=family in LINEAR_MODELS).fit(development)
        assert list(used) == list(expected.get_feature_names_out())
    ridge = joblib.load(run / "models/ridge.joblib")
    assert ridge.estimator_.regressor_.named_steps["model"].alpha == 123.0
    other = build_preprocessor("location").fit(development).get_feature_names_out()
    assert list(ridge.estimator_.regressor_.named_steps["preprocess"].get_feature_names_out()) != list(other)


def test_rehearsal_fits_only_on_the_rows_outside_fold_zero(tuned_repository, monkeypatch):
    root, prepared = tuned_repository
    development, _ = load_development(root, ExperimentConfig.load(Path(prepared), root))
    fold0, rest = development[development.fold.eq(0)], development[development.fold.ne(0)]
    seen, real = {}, evaluate_module.evaluate_models

    def spy(directory, config, families, train, heldout, **kwargs):
        seen.update(train=set(train.id), heldout=set(heldout.id))
        return real(directory, config, families, train, heldout, **kwargs)

    monkeypatch.setattr(evaluate_module, "evaluate_models", spy)
    assert evaluate_main(["--config", prepared, "--run-id", "r1", "--rehearsal", "--quick",
                          "--selection", "artifacts/runs/p4s/selection.json"]) == 0
    run = root / "artifacts/runs/r1"
    result = json.loads((run / "result.json").read_text())
    assert result["training_rows"] == len(rest) and result["heldout_rows"] == len(fold0)
    assert seen["train"] == set(rest.id) and seen["heldout"] == set(fold0.id)
    assert not seen["train"] & set(fold0.id)
    assert set(pd.read_csv(run / "predictions.csv").id) == set(fold0.id)
    for name in ("dummy", "ridge"):
        assert joblib.load(run / "models" / f"{name}.joblib").training_rows_ == len(rest)


def test_in_depth_analysis_follows_the_cross_validation_choice_not_the_heldout_leader(tuned_repository, monkeypatch):
    root, prepared = tuned_repository
    selection = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())
    selection["families"]["ridge"]["mean_mae"] = 1.0               # ridge is the development-CV choice ...
    selection["families"]["dummy"]["mean_mae"] = 500.0
    write(root / "cv-first.json", selection)
    figure_calls, real = [], evaluate_module.write_result_figures
    monkeypatch.setattr(evaluate_module, "write_result_figures",
                        lambda *args, **kwargs: figure_calls.append(kwargs) or real(*args, **kwargs))
    assert evaluate_main(["--config", prepared, "--run-id", "cv1", "--rehearsal", "--quick",
                          "--selection", "cv-first.json"]) == 0
    run = root / "artifacts/runs/cv1"
    result = json.loads((run / "result.json").read_text())
    metrics = pd.read_csv(run / "metrics.csv")
    heldout_leader = metrics.loc[metrics.mae.idxmin(), "model"]
    assert heldout_leader == "dummy"                              # ... while the median predictor wins on this fold
    assert "best_model" not in result
    assert result["cv_selected_model"] == "ridge" and result["lowest_heldout_mae_model"] == "dummy"
    assert metrics.model.tolist() == ["ridge", "dummy"] and metrics.cv_mean_mae.is_monotonic_increasing
    assert {"mae", "mae_ci_low", "mae_ci_high"} <= set(metrics.columns)
    paired = pd.read_csv(run / "paired_differences.csv")
    assert set(paired.reference) == {"dummy", "ridge"}
    predictions = pd.read_csv(run / "predictions.csv")
    assert predictions.model.iloc[0] == "ridge"
    for group in ("room_type", "price_band"):
        expected = grouped_errors(add_price_band(predictions[predictions.model == "ridge"]), group)
        pd.testing.assert_frame_equal(pd.read_csv(run / f"errors_by_{group}.csv"),
                                      expected.astype({group: str}), check_dtype=False)
    assert (run / "importance_ridge.csv").exists() and (run / "coefficients_ridge.csv").exists()
    assert not (run / "importance_dummy.csv").exists()            # the held-out leader is not analysed in depth
    assert figure_calls and figure_calls[0]["best"] == "ridge"


def test_rehearsal_refuses_a_frozen_parameter_the_model_does_not_have(tuned_repository, capsys):
    root, prepared = tuned_repository
    selection = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())
    selection["families"]["ridge"]["params"] = {"not_a_parameter": 1.0}
    write(root / "bad-params.json", selection)
    before = run_dirs(root)
    with pytest.raises(SystemExit) as stop:
        evaluate_main(["--config", prepared, "--run-id", "bad", "--rehearsal", "--quick",
                       "--selection", "bad-params.json"])
    assert stop.value.code == 2 and "not_a_parameter" in capsys.readouterr().err
    assert run_dirs(root) == before


def test_final_run_refuses_a_frozen_parameter_the_model_does_not_have_before_the_test_set_is_read(
        tuned_repository, monkeypatch, capsys):
    root, prepared = tuned_repository

    def forbidden(*args, **kwargs):
        raise AssertionError("The held-out partition was opened")

    monkeypatch.setattr(evaluate_module, "load_test", forbidden)
    families = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())["families"]
    families["ridge"]["params"] = {"not_a_parameter": 1.0}
    freeze(root, families)
    before = run_dirs(root)
    with pytest.raises(SystemExit) as stop:
        evaluate_main(["--config", prepared, "--run-id", "bad"])
    assert stop.value.code == 2 and "not_a_parameter" in capsys.readouterr().err
    assert run_dirs(root) == before


def test_evaluation_pins_numerical_threads_and_releases_them(tuned_repository, monkeypatch):
    import threadpoolctl
    _, prepared = tuned_repository
    seen, real = [], evaluate_module.evaluate_models
    before = [m["num_threads"] for m in threadpoolctl.threadpool_info()]

    def spy(*args, **kwargs):
        seen.append([m["num_threads"] for m in threadpoolctl.threadpool_info()])
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluate_module, "evaluate_models", spy)
    assert evaluate_main(["--config", prepared, "--run-id", "pin", "--rehearsal", "--quick",
                          "--selection", "artifacts/runs/p4s/selection.json"]) == 0
    assert seen and set(seen[0]) == {1}
    assert [m["num_threads"] for m in threadpoolctl.threadpool_info()] == before


def test_selection_result_records_the_dataset_and_split_hashes(tuned_repository):
    root, prepared = tuned_repository
    result = json.loads((root / "artifacts/runs/p4s/result.json").read_text())
    config = ExperimentConfig.load(Path(prepared), root)
    assert result["data_sha256"] == sha256(root / config.data_path)
    assert result["split_manifest_sha256"] == sha256(root / config.split_manifest_path)
    tuning = json.loads((root / "artifacts/runs/p4/manifest.json").read_text())
    assert (result["data_sha256"], result["split_manifest_sha256"]) == (
        tuning["data_sha256"], tuning["split_manifest_sha256"])


def test_load_test_refuses_a_test_partition_changed_after_preparation(tuned_repository):
    root, prepared = tuned_repository
    config = ExperimentConfig.load(Path(prepared), root)
    path = root / "artifacts/runs/p1/data/splits/test.csv"
    frame, _ = load_test(root, config)                             # untouched synthetic partition loads
    assert len(frame) > 0
    path.write_text(path.read_text().replace("\n", "\n", 1) + " ")  # any byte changed after Phase 1
    with pytest.raises(DataValidationError, match="does not match the passed Phase 1 record"):
        load_test(root, config)


def test_grouped_errors_keep_rows_with_a_missing_group():
    frame = pd.DataFrame({"actual": [10., 20., 30., 40.], "predicted": [11., 22., 33., 44.],
                          "room_type": ["a", None, "b", None]})
    grouped = grouped_errors(frame, "room_type")
    assert grouped["rows"].sum() == len(frame)
    assert grouped.room_type.isna().sum() == 1 and grouped.loc[grouped.room_type.isna(), "rows"].item() == 2
