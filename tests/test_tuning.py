"""Search spaces, fold-exact CV, determinism, convergence handling, selection, CLIs."""

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import threadpoolctl
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from airbnb_ml.config import MODELS
from airbnb_ml.models.registry import MODEL_ORDER, build_model
from airbnb_ml.prepare import main as prepare_main
from airbnb_ml.select import main as select_main
from airbnb_ml.tune import main as tune_main
from airbnb_ml.preprocessing.splits import development_cv
import airbnb_ml.training.ablation as ablation_module
from airbnb_ml.training.ablation import ABLATION_FEATURE_SETS, ablate
import airbnb_ml.training.search as search_module
from airbnb_ml.training.selection import select
from airbnb_ml.training.search import (
    PARAM_PREFIX, SEARCH_SPACES, case_id, cv_scores, sample_candidates, tune_case,
)

from test_data_preparation import raw_frame, saved_repository  # noqa: F401


@pytest.fixture
def development():
    rng = np.random.default_rng(3)
    n = 250
    boroughs = rng.choice(["Manhattan", "Brooklyn", "Queens"], n)
    rooms = rng.choice(["Entire home/apt", "Private room"], n)
    lat, lon = rng.uniform(40.6, 40.85, n), rng.uniform(-74.02, -73.85, n)
    price = np.exp(4.2 + 0.6 * (rooms == "Entire home/apt") + 0.4 * (boroughs == "Manhattan")
                   - 2 * np.hypot(lat - 40.758, lon + 73.985) + rng.normal(0, .3, n))
    return pd.DataFrame({
        "id": np.arange(1, n + 1), "name": "x", "host_id": rng.integers(1, 80, n), "host_name": "h",
        "neighbourhood_group": boroughs, "neighbourhood": rng.choice(["A", "B", "C", "D"], n),
        "latitude": lat, "longitude": lon, "room_type": rooms, "price": np.round(price) + 1,
        "minimum_nights": rng.integers(1, 30, n), "number_of_reviews": rng.integers(0, 50, n),
        "last_review": None, "reviews_per_month": rng.uniform(0, 3, n),
        "calculated_host_listings_count": rng.integers(1, 5, n), "availability_365": rng.integers(0, 365, n),
        "fold": np.arange(n) % 5,
    })


@pytest.fixture
def config(saved_repository):
    return saved_repository[1]


def test_every_family_has_a_space_with_valid_parameter_names(config):
    assert set(SEARCH_SPACES) == set(MODELS)
    for family in MODELS:
        valid = build_model(replace(config, model=family), profile="smoke").get_params(deep=True)
        assert all(PARAM_PREFIX + name in valid for name in SEARCH_SPACES[family]), family


def test_candidates_are_seeded_and_untunable_families_get_one():
    assert sample_candidates("dummy", 20, 42) == [{}] and sample_candidates("ols", 20, 42) == [{}]
    first, second = sample_candidates("xgboost", 20, 42), sample_candidates("xgboost", 20, 42)
    assert len(first) == 20 and first == second and first != sample_candidates("xgboost", 20, 43)
    alphas = [c["alpha"] for c in sample_candidates("lasso", 2000, 0)]
    assert min(alphas) < 1e-3 and max(alphas) > 1


def test_cv_scores_use_saved_folds_and_dollar_targets(config, development):
    model = build_model(replace(config, model="dummy"), profile="smoke")
    scores = cv_scores(model, development, development_cv(development, 5))
    for fold in range(5):
        train, valid = development[development.fold != fold], development[development.fold == fold]
        assert scores["fold_mae"][fold] == pytest.approx(np.mean(np.abs(valid.price - np.median(train.price))), rel=1e-12)
    assert scores["mean_mae"] == pytest.approx(np.mean(scores["fold_mae"]))
    assert scores["std_mae"] == pytest.approx(np.std(scores["fold_mae"], ddof=1))


@pytest.mark.parametrize("family", sorted(MODELS))
def test_tune_case_is_deterministic_and_picks_the_best_candidate(config, development, family):
    target = "raw" if family == "dummy" else "log1p"
    case = replace(config, model=family, target_transform=target, feature_set="geo")
    first = tune_case(case, development, profile="smoke", n_iter=3)
    second = tune_case(case, development, profile="smoke", n_iter=3)
    assert first["params"] == second["params"]
    assert first["fold_mae"] == pytest.approx(second["fold_mae"], rel=1e-9)
    assert first["mean_mae"] == min(c["mean_mae"] for c in first["candidates"])
    assert len(first["fold_mae"]) == 5 and np.isfinite(first["fold_mae"]).all()
    assert first["case_id"] == case_id(case) == f"{family}__{target}__geo__none"


def test_real_convergence_warnings_are_counted(config, development):
    lasso = build_model(replace(config, model="lasso", target_transform="log1p"), profile="smoke")
    lasso.set_params(**{PARAM_PREFIX + "max_iter": 1, PARAM_PREFIX + "alpha": 1e-4, PARAM_PREFIX + "tol": 1e-12})
    assert cv_scores(lasso, development, development_cv(development, 5))["convergence_warnings"] > 0
    ridge = build_model(replace(config, model="ridge", target_transform="log1p"), profile="smoke")
    assert cv_scores(ridge, development, development_cv(development, 5))["convergence_warnings"] == 0


@pytest.mark.parametrize("family", ["ridge", "random_forest", "xgboost"])
def test_parallel_workers_give_identical_results(config, development, family):
    case = replace(config, model=family, target_transform="log1p")
    serial = tune_case(case, development, profile="smoke", n_iter=3, workers=1)
    parallel = tune_case(case, development, profile="smoke", n_iter=3, workers=2)
    assert serial["params"] == parallel["params"] and serial["fold_mae"] == parallel["fold_mae"]


def test_unconverged_candidates_are_never_chosen(config, development, monkeypatch):
    real = search_module.evaluate_params
    calls = []

    def fake(config, params, development, profile):
        scores = real(config, params, development, profile)
        calls.append(params)
        if len(calls) == 1:                     # make the first candidate look best but unconverged
            scores.update(mean_mae=0.0, convergence_warnings=2)
        return scores

    monkeypatch.setattr(search_module, "evaluate_params", fake)
    case = replace(config, model="lasso", target_transform="log1p")
    result = tune_case(case, development, profile="smoke", n_iter=3)
    assert result["mean_mae"] > 0 and result["convergence_warnings"] == 0
    assert sum(c["convergence_warnings"] > 0 for c in result["candidates"]) == 1

    monkeypatch.setattr(search_module, "evaluate_params",
                        lambda *a: {**real(*a), "convergence_warnings": 1})
    with pytest.raises(ValueError, match="No converged candidate"):
        tune_case(case, development, profile="smoke", n_iter=2)


def test_ablation_variants_and_paired_fold_deltas(config, development):
    records = ablate(replace(config, model="ridge", target_transform="log1p"), {"alpha": 1.0}, development, profile="smoke")
    variants = [(r["feature_set"], r["outlier_policy"]) for r in records]
    assert variants == [*((fs, "none") for fs in ABLATION_FEATURE_SETS), ("location", "train_quantile_cap")]
    location = records[1]
    assert location["mean_delta_vs_location"] == 0 and location["folds_improved"] == 0
    for r in records:
        delta = np.array(r["fold_mae"]) - np.array(location["fold_mae"])
        np.testing.assert_allclose(r["delta_vs_location_fold_mae"], delta, rtol=1e-12, atol=1e-12)
        assert r["folds_improved"] == int((delta < 0).sum()) and r["target_transform"] == "log1p"


def test_parallel_ablation_matches_serial(config, development):
    base = replace(config, model="ridge", target_transform="log1p")
    serial = ablate(base, {"alpha": 1.0}, development, profile="smoke", workers=1)
    parallel = ablate(base, {"alpha": 1.0}, development, profile="smoke", workers=2)
    assert len(serial) == len(parallel) == 6
    for s, p in zip(serial, parallel):
        s, p = dict(s), dict(p)
        s.pop("fit_seconds"), p.pop("fit_seconds")
        assert s == p


def test_ablation_uses_the_supplied_parameters(config, development, monkeypatch):
    seen = []
    real = ablation_module.evaluate_params
    monkeypatch.setattr(ablation_module, "evaluate_params",
                        lambda c, params, d, p: seen.append(dict(params)) or real(c, params, d, p))
    ablate(replace(config, model="ridge"), {"alpha": 7.5}, development, profile="smoke")
    assert seen == [{"alpha": 7.5}] * 6


def rec(model, mae, std=1.0, conv=0, fs="location", target="log1p", policy="none"):
    return {"model": model, "mean_mae": mae, "std_mae": std, "fold_mae": [mae] * 5, "convergence_warnings": conv,
            "feature_set": fs, "target_transform": target, "outlier_policy": policy, "outlier_quantile": None,
            "params": {}, "case_id": f"{model}__{target}__{fs}__{policy}", "candidates": [{"x": 1}]}


def test_selection_ignores_capped_cases():
    capped = "train_quantile_cap"
    out = select([rec("ridge", 50, policy=capped), rec("ridge", 60)])
    assert out["families"]["ridge"]["outlier_policy"] == "none" and out["families"]["ridge"]["mean_mae"] == 60
    with pytest.raises(ValueError, match="ridge"):
        select([rec("ridge", 50, policy=capped)])


def test_selection_picks_lowest_listing_time_mae_per_family_and_ranks():
    out = select([rec("ridge", 60), rec("ridge", 58, fs="geo"), rec("ridge", 50, fs="full"),
                  rec("ridge", 51, fs="location_reviews"), rec("xgboost", 55), rec("dummy", 80, target="raw")])
    assert out["families"]["ridge"]["feature_set"] == "geo"       # review/availability sets are never selectable
    assert [r["model"] for r in out["ranking"]] == ["xgboost", "ridge", "dummy"]
    assert "candidates" not in out["families"]["ridge"] and out["team_approved"] is False


def test_selection_skips_unconverged_and_reports_one_standard_error_set():
    out = select([rec("lasso", 40, conv=3), rec("lasso", 61), rec("xgboost", 55, std=10), rec("ridge", 58)])
    assert out["families"]["lasso"]["mean_mae"] == 61
    assert out["within_one_se_of_best"] == ["xgboost", "ridge"]       # 55 + 10/sqrt(5) = 59.47


def test_selection_fails_if_a_family_has_no_valid_case():
    with pytest.raises(ValueError, match="lasso"):
        select([rec("lasso", 40, conv=1), rec("lasso", 39, fs="full")])


def test_tune_batches_then_select_end_to_end(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--config", "configs/default.json", "--run-id", "p1"]) == 0
    prepared = "artifacts/runs/p1/prepared_config.json"
    quick = ["--config", prepared, "--profile", "quick"]
    assert tune_main([*quick, "--run-id", "p4a", "--families", "dummy", "ridge"]) == 0
    assert tune_main([*quick, "--run-id", "p4b", "--families", "decision_tree"]) == 0
    run = root / "artifacts/runs/p4a"
    result = json.loads((run / "result.json").read_text())
    assert result["status"] == "passed" and result["stage"] == "phase4_tuning" and not result["test_features_read"]
    summary = pd.read_csv(run / "tuning_summary.csv")
    assert len(summary) == 5 and set(summary.feature_set) == {"location", "geo"}     # dummy 1 + ridge 4
    geography = pd.read_csv(run / "geography_comparison.csv")
    assert geography.model.tolist() == ["ridge", "ridge"] and set(geography.target_transform) == {"raw", "log1p"}
    assert len(pd.read_csv(run / "ablation_summary.csv")) == 6

    merge = ["--config", prepared, "--runs", "p4a", "p4b"]
    assert select_main([*merge, "--run-id", "p4s", "--rehearsal"]) == 0
    selection = json.loads((root / "artifacts/runs/p4s/selection.json").read_text())
    assert set(selection["families"]) == {"dummy", "ridge", "decision_tree"} and selection["freezable"] is False
    assert all(r["feature_set"] in {"basic", "location", "geo"} for r in selection["families"].values())
    assert len(pd.read_csv(root / "artifacts/runs/p4s/tuning_summary.csv")) == 9

    for bad in ([*merge, "--run-id", "x1"],                                   # partial + quick without --rehearsal
                ["--config", prepared, "--runs", "p4a", "p4a", "--run-id", "x2", "--rehearsal"],   # duplicate family
                [*quick, "--run-id", "p4a", "--families", "dummy"]):          # existing run id
        with pytest.raises(SystemExit) as stop:
            (tune_main if "--profile" in bad else select_main)(bad)
        assert stop.value.code == 2


def test_select_rejects_a_tampered_source_run(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--config", "configs/default.json", "--run-id", "p1"]) == 0
    prepared = "artifacts/runs/p1/prepared_config.json"
    assert tune_main(["--config", prepared, "--profile", "quick", "--run-id", "p4", "--families", "dummy"]) == 0
    record = root / "artifacts/runs/p4/tuning/dummy__raw__location__none.json"
    record.write_text(record.read_text().replace('"mean_mae"', '"mean_mae" '))
    with pytest.raises(SystemExit) as stop:
        select_main(["--config", prepared, "--runs", "p4", "--run-id", "s", "--rehearsal"])
    assert stop.value.code == 2


@pytest.fixture
def quick_dummy_run(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--config", "configs/default.json", "--run-id", "p1"]) == 0
    prepared = "artifacts/runs/p1/prepared_config.json"
    assert tune_main(["--config", prepared, "--profile", "quick", "--run-id", "p4", "--families", "dummy"]) == 0
    return root, prepared, root / "artifacts/runs/p4"


def edit_result(run, **changes):
    path = run / "result.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def refused(prepared, *extra):
    with pytest.raises(SystemExit) as stop:
        select_main(["--config", prepared, "--runs", "p4", "--run-id", "s", *extra])
    assert stop.value.code == 2


def test_select_rejects_a_file_added_to_the_run_afterwards(quick_dummy_run, capsys):
    root, prepared, run = quick_dummy_run
    record = run / "tuning/dummy__raw__location__none.json"
    (run / "tuning/extra__raw__location__none.json").write_text(record.read_text())
    refused(prepared, "--rehearsal")
    assert "extra__raw__location__none.json" in capsys.readouterr().err
    assert not (root / "artifacts/runs/s").exists()


def test_select_rejects_a_missing_output_file(quick_dummy_run, capsys):
    root, prepared, run = quick_dummy_run
    (run / "environment.json").unlink()
    refused(prepared, "--rehearsal")
    error = capsys.readouterr().err
    assert "missing: ['environment.json']" in error
    assert not (root / "artifacts/runs/s").exists()


def test_select_rejects_a_profile_that_disagrees_with_the_records(quick_dummy_run, capsys):
    _, prepared, run = quick_dummy_run
    edit_result(run, profile="standard")                  # the records say smoke
    refused(prepared)
    assert "profile" in capsys.readouterr().err


def test_select_rejects_a_quick_result_whose_records_say_standard(quick_dummy_run, capsys):
    _, prepared, run = quick_dummy_run                    # result.json says quick (smoke records); make records standard
    for path in (run / "tuning").glob("*.json"):
        path.write_text(path.read_text().replace('"profile": "smoke"', '"profile": "standard"'))
    result = json.loads((run / "result.json").read_text())
    for path in (run / "tuning").glob("*.json"):
        result["outputs_sha256"][f"tuning/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (run / "result.json").write_text(json.dumps(result))
    refused(prepared, "--rehearsal")
    assert "record profiles disagree" in capsys.readouterr().err


def test_select_rejects_an_unknown_result_profile(quick_dummy_run, capsys):
    _, prepared, run = quick_dummy_run
    edit_result(run, profile="turbo")
    refused(prepared, "--rehearsal")
    error = capsys.readouterr().err
    assert "turbo" in error and "quick" in error and "standard" in error


def test_select_rejects_a_record_family_missing_from_result_families(quick_dummy_run, capsys):
    _, prepared, run = quick_dummy_run
    edit_result(run, families=[])                         # the records still hold dummy
    refused(prepared, "--rehearsal")
    error = capsys.readouterr().err
    assert "disagree with the records' families ['dummy']" in error


def test_select_rejects_families_that_disagree_with_the_records(quick_dummy_run, capsys):
    _, prepared, run = quick_dummy_run
    edit_result(run, families=["dummy", "ridge"])
    refused(prepared, "--rehearsal")
    assert "famil" in capsys.readouterr().err


def test_family_coverage_requires_each_of_the_nine_exactly_once():
    from airbnb_ml.select import check_families
    check_families(list(MODEL_ORDER), require_all=True)
    check_families(["ridge", "dummy"], require_all=False)
    with pytest.raises(ValueError, match="Missing families.*xgboost"):
        check_families([f for f in MODEL_ORDER if f != "xgboost"], require_all=True)
    with pytest.raises(ValueError, match="more than one"):
        check_families([*MODEL_ORDER, "ridge"], require_all=True)
    with pytest.raises(ValueError, match="more than one"):
        check_families(["ridge", "ridge"], require_all=False)
    with pytest.raises(ValueError, match="Unexpected families.*gradient_boost"):
        check_families(["ridge", "gradient_boost"], require_all=False)
    with pytest.raises(ValueError, match="Unexpected families.*gradient_boost"):
        check_families([*MODEL_ORDER, "gradient_boost"], require_all=True)


def test_worker_count_does_not_change_tuning_results_and_threads_are_released(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    assert prepare_main(["--config", "configs/default.json", "--run-id", "p1"]) == 0
    base = ["--config", "artifacts/runs/p1/prepared_config.json", "--profile", "quick",
            "--families", "ridge", "random_forest"]
    threads = [m["num_threads"] for m in threadpoolctl.threadpool_info()]
    assert tune_main([*base, "--run-id", "w1", "--workers", "1"]) == 0
    assert [m["num_threads"] for m in threadpoolctl.threadpool_info()] == threads
    assert tune_main([*base, "--run-id", "w2", "--workers", "2"]) == 0
    assert [m["num_threads"] for m in threadpoolctl.threadpool_info()] == threads
    for name in ("tuning_summary.csv", "geography_comparison.csv", "ablation_summary.csv"):
        one = pd.read_csv(root / "artifacts/runs/w1" / name).drop(columns="fit_seconds", errors="ignore")
        two = pd.read_csv(root / "artifacts/runs/w2" / name).drop(columns="fit_seconds", errors="ignore")
        pd.testing.assert_frame_equal(one, two, check_exact=True)



def poison_fold_zero(development):
    """Corrupt every value of the fold-0 rows that a fit could possibly read."""
    poisoned = development.copy()
    held = poisoned.fold.eq(0)
    poisoned.loc[held, ["price", "minimum_nights", "number_of_reviews", "availability_365"]] = 1e6
    poisoned.loc[held, ["latitude", "longitude"]] = [40.9, -73.7]
    poisoned.loc[held, "neighbourhood"] = "POISON"
    return poisoned


def fold_zero_estimator_predictions(make_estimator, frame, scored_rows):
    """Run the search's own CV (saved-fold splitter, cross_validate) and predict with the split-0 estimator."""
    result = cross_validate(make_estimator(frame), frame, frame.price.to_numpy(dtype=float),
                            cv=development_cv(frame, 5), return_estimator=True, error_score="raise",
                            scoring="neg_mean_absolute_error")
    return result["estimator"][0].predict(scored_rows)       # PredefinedSplit's first split validates on fold 0


def assert_fold_zero_isolated(make_estimator, development):
    poisoned = poison_fold_zero(development)
    assert not poisoned.equals(development)
    np.testing.assert_array_equal(fold_zero_estimator_predictions(make_estimator, development, development),
                                  fold_zero_estimator_predictions(make_estimator, poisoned, development))


@pytest.mark.parametrize("family", ["ridge", "lasso", "random_forest", "xgboost"])
@pytest.mark.parametrize("feature_set", ["location", "geo"])
def test_validation_rows_cannot_influence_a_training_fit(config, development, family, feature_set):
    """The estimator CV trains for validation fold 0 is blind to every value in fold 0."""
    case = replace(config, model=family, target_transform="log1p", feature_set=feature_set)
    assert_fold_zero_isolated(lambda frame: build_model(case, profile="smoke"), development)


def test_validation_rows_cannot_influence_a_capped_training_fit(config, development):
    case = replace(config, model="ridge", target_transform="log1p", feature_set="location",
                   outlier_policy="train_quantile_cap", outlier_quantile=0.99)
    assert_fold_zero_isolated(lambda frame: build_model(case, profile="smoke"), development)


def test_the_isolation_check_fails_for_a_pipeline_that_fits_its_scaler_on_the_whole_frame(development):
    """Negative control: a scaler fitted on all rows before CV leaks fold 0 into the split-0 estimator."""
    def leaky(frame):
        scaler = StandardScaler().fit(frame[["minimum_nights", "number_of_reviews"]])
        return make_pipeline(FunctionTransformer(lambda X: scaler.transform(X[["minimum_nights", "number_of_reviews"]])),
                             Ridge(alpha=1.0))

    with pytest.raises(AssertionError):
        assert_fold_zero_isolated(leaky, development)


def test_cv_scores_ignore_validation_targets_when_fitting(config, development):
    """Changing only validation prices may change the score, never the predictions behind it."""
    case = replace(config, model="ridge", target_transform="log1p", feature_set="geo")
    train, valid = development[development.fold != 0], development[development.fold == 0]
    model = build_model(case, profile="smoke").fit(train, train.price)
    shuffled = valid.assign(price=valid.price.to_numpy()[::-1])
    np.testing.assert_array_equal(model.predict(valid), model.predict(shuffled))
