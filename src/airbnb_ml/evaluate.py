"""Phase 5: evaluate frozen models on the held-out partition (or rehearse on a development fold)."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import joblib
from joblib import parallel_config
import pandas as pd
from threadpoolctl import threadpool_limits

from airbnb_ml.config import ExperimentConfig, project_path
from airbnb_ml.evaluation.errors import add_price_band, grouped_errors
from airbnb_ml.evaluation.interpret import linear_coefficients, raw_permutation_importance
from airbnb_ml.evaluation.metrics import bootstrap_mae_ci, paired_mae_difference, regression_metrics
from airbnb_ml.features.definitions import LINEAR_MODELS, get_feature_set
from airbnb_ml.models.registry import MODEL_ORDER, build_model
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.preprocessing.heldout import final_evaluation_done, load_frozen_selection, load_test
from airbnb_ml.provenance import initialize_run, sha256, write_json
from airbnb_ml.training.search import PARAM_PREFIX
from airbnb_ml.visualization.results import write_result_figures


REQUIRED_ENTRY_KEYS = ("feature_set", "target_transform", "outlier_policy", "outlier_quantile", "params", "mean_mae")


def validate_families(selection):
    """Refuse a malformed selection before any run directory exists or the test partition is read."""
    families = selection.get("families") if isinstance(selection, dict) else None
    if not isinstance(families, dict) or not families:
        raise ValueError("Selection has no model families")
    unknown = sorted(set(families) - set(MODEL_ORDER))
    if unknown:
        raise ValueError(f"Selection names unknown model families: {unknown}")
    for family, entry in families.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Selection entry for {family} must be an object")
        missing = [key for key in REQUIRED_ENTRY_KEYS if key not in entry]
        if missing:
            raise ValueError(f"Selection entry for {family} is missing {missing}")
        if not isinstance(entry["params"], dict):
            raise ValueError(f"Selection entry for {family} has params that are not an object")
    return families


def validate_models(config, families, *, profile):
    """Build every frozen model and apply its parameters, so a bad name or value fails before the test set is read."""
    for family in [f for f in MODEL_ORDER if f in families]:
        frozen = families[family]
        if frozen["target_transform"] not in ("raw", "log1p"):
            raise ValueError(f"Selection entry for {family} has unknown target_transform {frozen['target_transform']!r}")
        case = replace(config, model=family, target_transform=frozen["target_transform"],
                       feature_set=frozen["feature_set"], outlier_policy=frozen["outlier_policy"],
                       outlier_quantile=frozen["outlier_quantile"])
        try:
            build_model(case, profile=profile).set_params(
                **{PARAM_PREFIX + name: value for name, value in frozen["params"].items()})
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Selection entry for {family} cannot be built: {exc}") from exc


def evaluate_models(directory, config, families, train, heldout, *, profile, repeats):
    """Fit each frozen configuration on `train`, score on `heldout`, and write every analysis output."""
    (directory / "models").mkdir()
    y_train, y = train.price.to_numpy(dtype=float), heldout.price.to_numpy(dtype=float)
    hosts = heldout.host_id.to_numpy()                   # intervals resample whole hosts, not single listings
    rows, predictions, fitted = [], {}, {}
    for family in [f for f in MODEL_ORDER if f in families]:
        frozen = families[family]
        case = replace(config, model=family, target_transform=frozen["target_transform"],
                       feature_set=frozen["feature_set"], outlier_policy=frozen["outlier_policy"],
                       outlier_quantile=frozen["outlier_quantile"])
        model = build_model(case, profile=profile)
        model.set_params(**{PARAM_PREFIX + name: value for name, value in frozen["params"].items()})
        started = time.perf_counter()
        model.fit(train, y_train)
        fit_seconds = time.perf_counter() - started
        predicted = model.predict(heldout)
        joblib.dump(model, directory / "models" / f"{family}.joblib")
        low, high = bootstrap_mae_ci(y, predicted, seed=config.seed, groups=hosts)
        rows.append({"model": family, **regression_metrics(y, predicted), "mae_ci_low": low, "mae_ci_high": high,
                     "fit_seconds": fit_seconds, "cv_mean_mae": frozen["mean_mae"],
                     "feature_set": case.feature_set, "target_transform": case.target_transform,
                     "outlier_policy": case.outlier_policy})
        predictions[family], fitted[family] = predicted, (model, case)
    # The pre-registered ranking is development cross-validation MAE; held-out scores never choose the model
    # analysed in depth. Rows were built in MODEL_ORDER, so the stable sort breaks ties by that order.
    metrics = pd.DataFrame(rows).sort_values("cv_mean_mae", kind="stable").reset_index(drop=True)
    metrics.to_csv(directory / "metrics.csv", index=False, mode="x")
    order, best = metrics.model.tolist(), metrics.model.iloc[0]
    long = pd.concat([pd.DataFrame({"model": f, "id": heldout.id.to_numpy(), "host_id": heldout.host_id.to_numpy(), "actual": y, "predicted": predictions[f],
                                    "neighbourhood_group": heldout.neighbourhood_group.to_numpy(),
                                    "room_type": heldout.room_type.to_numpy()}) for f in order], ignore_index=True)
    long.to_csv(directory / "predictions.csv", index=False, mode="x")
    references = [r for r in dict.fromkeys(["dummy", best]) if r in predictions]
    pd.DataFrame([{"model": f, "reference": r, **paired_mae_difference(y, predictions[f], predictions[r], seed=config.seed, groups=hosts)}
                  for r in references for f in order if f != r],
                 columns=["model", "reference", "mean", "low", "high"]).to_csv(
        directory / "paired_differences.csv", index=False, mode="x")
    best_frame = add_price_band(long[long.model == best])
    for group in ("neighbourhood_group", "room_type", "price_band"):
        grouped_errors(best_frame, group).to_csv(directory / f"errors_by_{group}.csv", index=False, mode="x")
    best_linear = next((f for f in order if f in LINEAR_MODELS), None)
    importance = None
    for family in dict.fromkeys(f for f in (best, best_linear) if f):
        model, case = fitted[family]
        table = raw_permutation_importance(model, heldout, y, get_feature_set(case.feature_set).columns,
                                           seed=config.seed, n_repeats=repeats)
        table.to_csv(directory / f"importance_{family}.csv", index=False, mode="x")
        importance = table if importance is None else importance
        if family in LINEAR_MODELS:
            linear_coefficients(model).to_csv(directory / f"coefficients_{family}.csv", index=False, mode="x")
    write_result_figures(long, importance, directory, best=best)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Passed Phase 1 prepared_config.json")
    parser.add_argument("--run-id")
    parser.add_argument("--rehearsal", action="store_true", help="Score on development fold 0; never opens the test partition")
    parser.add_argument("--selection", type=Path, help="Rehearsal only: a Phase 4 selection.json")
    parser.add_argument("--quick", action="store_true", help="Rehearsal only: small estimators")
    args = parser.parse_args(argv)
    if args.rehearsal != (args.selection is not None) or (args.quick and not args.rehearsal):
        parser.error("--selection is required with --rehearsal; --selection and --quick are rehearsal-only")
    root = Path.cwd()
    stage = "phase5_rehearsal" if args.rehearsal else "phase5_final_evaluation"
    try:
        config = ExperimentConfig.load(args.config, root)
        if args.rehearsal:
            selection = json.loads(project_path(root, args.selection.as_posix()).read_text())
            validate_families(selection)
        else:
            selection = load_frozen_selection(root)
            validate_families(selection)
            done = final_evaluation_done(root, config.output_dir)
            if done:
                raise ValueError(f"The held-out partition was already evaluated ({done}); it is evaluated once")
        profile = "smoke" if args.quick else "standard"
        validate_models(config, selection["families"], profile=profile)
        development, inputs = load_development(root, config)
        directory = initialize_run(root, config, args.run_id, stage=stage)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Evaluation could not start: {exc}\n")
    print(f"Run directory: {directory.relative_to(root)}", flush=True)
    stack = ExitStack()
    try:
        # Single-threaded numerical libraries (same pin as tune.py) so scores do not depend on the machine's load.
        stack.enter_context(threadpool_limits(limits=1))
        stack.enter_context(parallel_config(backend="loky", inner_max_num_threads=1))
        if args.rehearsal:
            train = development[development.fold.ne(0)].reset_index(drop=True)
            heldout = development[development.fold.eq(0)].reset_index(drop=True)
            label = "development fold 0"
        else:
            train = development
            heldout, test_inputs = load_test(root, config)
            inputs = {**inputs, **test_inputs}
            label = "test partition"
        metrics = evaluate_models(directory, config, selection["families"], train, heldout,
                                  profile=profile, repeats=2 if args.quick else 5)
        if inputs != {name: sha256(root / name) for name in inputs}:
            raise ValueError("Inputs changed during evaluation")
        outputs = {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}
        write_json(directory / "result.json", {
            "status": "passed", "stage": stage, "heldout": label, "heldout_rows": len(heldout),
            "training_rows": len(train), "families": metrics.model.tolist(), "cv_selected_model": metrics.model.iloc[0],
            "lowest_heldout_mae_model": metrics.model.loc[metrics.mae.idxmin()],
            "interval_method": "host-clustered percentile bootstrap (95%, 2000 resamples of host_id)",
            "test_set_status": config.test_set_status, "test_features_read": not args.rehearsal,
            "outputs_sha256": outputs})
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Phase 5 failed: {exc}", file=sys.stderr)
        return 1
    finally:
        stack.close()
    print(f"{stage} passed on the {label}. CV-selected model: {metrics.model.iloc[0]}, "
          f"held-out MAE ${metrics.mae.iloc[0]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
