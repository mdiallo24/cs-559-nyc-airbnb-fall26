"""Phase 4: tune model families on the saved development folds and run ablations."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from importlib import metadata
from pathlib import Path
import platform
import sys

from joblib import parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.models.registry import MODEL_ORDER
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.provenance import initialize_run, sha256, write_json
from airbnb_ml.training.ablation import ablate, reference_record
from airbnb_ml.training.search import tune_case

PRIMARY_FEATURE_SETS = ("location", "geo")
SUMMARY_COLUMNS = ["case_id", "model", "target_transform", "feature_set", "outlier_policy", "mean_mae", "std_mae",
                   "mean_rmse", "mean_r2", "fit_seconds", "convergence_warnings"]
ABLATION_COLUMNS = SUMMARY_COLUMNS + ["mean_delta_vs_location", "folds_improved"]
GEOGRAPHY_COLUMNS = ["model", "target_transform", "location_mean_mae", "geo_mean_mae", "mean_delta_geo_minus_location",
                     "folds_improved"]


def geography_row(location: dict, geo: dict) -> dict:
    delta = np.array(geo["fold_mae"]) - np.array(location["fold_mae"])
    return {"model": geo["model"], "target_transform": geo["target_transform"],
            "location_mean_mae": location["mean_mae"], "geo_mean_mae": geo["mean_mae"],
            "mean_delta_geo_minus_location": float(delta.mean()), "folds_improved": int((delta < 0).sum())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Passed Phase 1 prepared_config.json")
    parser.add_argument("--run-id")
    parser.add_argument("--profile", choices=("standard", "quick"), default="standard")
    parser.add_argument("--families", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--workers", type=int, default=1, help="Parallel candidate processes; estimators stay single-threaded")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path.cwd()
    estimator_profile, n_iter = ("smoke", 2) if args.profile == "quick" else ("standard", None)
    try:
        config = ExperimentConfig.load(args.config, root)
        development, inputs = load_development(root, config)
        directory = initialize_run(root, config, args.run_id, stage="phase4_tuning")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Tuning could not start: {exc}\n")
    print(f"Run directory: {directory.relative_to(root)}", flush=True)
    try:
        # Single-threaded BLAS everywhere: multi-threaded and single-threaded OLS differ by ~1e-4 dollars,
        # which would break the ablation reproduction check below when --workers > 1.
        stack = ExitStack()
        stack.enter_context(threadpool_limits(limits=1))
        stack.enter_context(parallel_config(backend="loky", inner_max_num_threads=1))
        write_json(directory / "development_inputs.json", inputs)
        write_json(directory / "environment.json", {
            "python": platform.python_version(), "platform": platform.platform(), "workers": args.workers,
            "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()}})
        (directory / "tuning").mkdir()
        (directory / "ablation").mkdir()
        tuned, ablations, geography = [], [], []
        families = [f for f in MODEL_ORDER if f in args.families]
        for family in families:
            cases = [("location", "raw")] if family == "dummy" else [
                (feature_set, target) for feature_set in PRIMARY_FEATURE_SETS for target in ("raw", "log1p")]
            by_case = {}
            for feature_set, target in cases:
                case = replace(config, model=family, target_transform=target, feature_set=feature_set,
                               outlier_policy="none", outlier_quantile=None)
                record = tune_case(case, development, profile=estimator_profile, n_iter=n_iter, workers=args.workers)
                write_json(directory / "tuning" / f"{record['case_id']}.json", record)
                print(f"{record['case_id']}: MAE {record['mean_mae']:.2f} +/- {record['std_mae']:.2f}", flush=True)
                by_case[feature_set, target] = record
            tuned += by_case.values()
            if family == "dummy":
                continue
            geography += [geography_row(by_case["location", t], by_case["geo", t]) for t in ("raw", "log1p")]
            best_location = min((by_case["location", t] for t in ("raw", "log1p")), key=lambda r: r["mean_mae"])
            base = replace(config, model=family, target_transform=best_location["target_transform"])
            records = ablate(base, best_location["params"], development, profile=estimator_profile,
                             workers=args.workers)
            if not np.allclose(reference_record(records)["fold_mae"], best_location["fold_mae"], rtol=1e-9, atol=1e-9):
                raise ValueError(f"{family}: refitting the tuned location case did not reproduce its fold scores")
            write_json(directory / "ablation" / f"{family}.json", records)
            ablations += records
        pd.DataFrame(tuned, columns=SUMMARY_COLUMNS).to_csv(directory / "tuning_summary.csv", index=False, mode="x")
        pd.DataFrame(geography, columns=GEOGRAPHY_COLUMNS).to_csv(directory / "geography_comparison.csv", index=False, mode="x")
        pd.DataFrame(ablations, columns=ABLATION_COLUMNS).to_csv(directory / "ablation_summary.csv", index=False, mode="x")
        if inputs != {name: sha256(root / name) for name in inputs}:
            raise ValueError("Development inputs changed during tuning")
        outputs = {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}
        write_json(directory / "result.json", {
            "status": "passed", "stage": "phase4_tuning", "profile": args.profile, "families": families,
            "tuning_cases": len(tuned), "ablation_cases": len(ablations),
            "test_features_read": False, "test_targets_read": False, "test_metrics_read": False,
            "test_set_status": config.test_set_status, "outputs_sha256": outputs})
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Phase 4 tuning failed: {exc}", file=sys.stderr)
        return 1
    finally:
        stack.close()
    print(f"Phase 4 tuning passed for {len(families)} families; merge runs with python -m airbnb_ml.select.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
