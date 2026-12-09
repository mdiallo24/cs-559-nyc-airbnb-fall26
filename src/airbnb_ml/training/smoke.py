"""One common development-only model compatibility workflow, without tuning."""

from dataclasses import replace
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from airbnb_ml.models.registry import MODEL_ORDER, build_model, json_parameters
from airbnb_ml.provenance import write_json


def smoke_partitions(development, *, seed, fold=0, training_rows=2048, validation_rows=512):
    if fold not in range(5) or training_rows < 2 or validation_rows < 2:
        raise ValueError("Use a fold in 0..4 and at least two training/validation rows")
    rng = np.random.default_rng(seed)
    frames = []
    for mask, limit in ((development.fold.ne(fold), training_rows), (development.fold.eq(fold), validation_rows)):
        available = np.flatnonzero(mask.to_numpy())
        if len(available) < 2:
            raise ValueError("Not enough development rows in selected training/validation partition")
        positions = np.sort(rng.choice(available, size=min(limit, len(available)), replace=False))
        frames.append(development.iloc[positions].copy().reset_index(drop=True))
    train, validation = frames
    if set(train.id) & set(validation.id):
        raise ValueError("Smoke training/validation IDs overlap")
    return train, validation


def run_smoke(development, config, directory, *, training_rows=2048, validation_rows=512, fold=0):
    train, validation = smoke_partitions(development, seed=config.seed, fold=fold,
                                         training_rows=training_rows, validation_rows=validation_rows)
    membership = pd.concat([
        train[["id", "host_id", "fold"]].assign(role="training"),
        validation[["id", "host_id", "fold"]].assign(role="validation"),
    ], ignore_index=True)
    membership.to_csv(directory / "smoke_membership.csv", index=False, mode="x")
    cases = directory / "cases"
    cases.mkdir(exist_ok=False)
    records = []
    # One outer job; estimator/BLAS parallelism is bounded by the explicit config.
    with threadpool_limits(limits=config.n_jobs):
        for family in MODEL_ORDER:
            for target in (("raw",) if family == "dummy" else ("raw", "log1p")):
                effective = replace(config, model=family, target_transform=target)
                if family == "dummy":
                    effective = replace(effective, outlier_policy="none", outlier_quantile=None)
                case_id = f"{family}__{target}"
                case_dir = cases / case_id
                case_dir.mkdir(exist_ok=False)
                write_json(case_dir / "config.json", effective.to_dict())
                record = {"case_id": case_id, "model": family, "target_transform": target,
                          "profile": "smoke", "training_rows": len(train), "validation_rows": len(validation),
                          "status": "failed"}
                caught = []
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        estimator = build_model(effective, profile="smoke")
                        inner = estimator.regressor.named_steps["model"]
                        write_json(case_dir / "parameters.json", {
                            "estimator_class": f"{type(inner).__module__}.{type(inner).__name__}",
                            "estimator_parameters": json_parameters(inner.get_params(deep=False)),
                            "profile": "smoke", "dense_input": "dense" in estimator.regressor.named_steps,
                        })
                        started = time.perf_counter()
                        fitted = estimator.fit(train, train.price.to_numpy())
                        record["fit_seconds"] = time.perf_counter() - started
                        started = time.perf_counter()
                        prediction = fitted.predict(validation)
                        record["predict_seconds"] = time.perf_counter() - started
                        if prediction.shape != (len(validation),) or not np.isfinite(prediction).all():
                            raise ValueError("Invalid prediction shape or nonfinite values")
                        names = fitted.estimator_.regressor_.named_steps["preprocess"].get_feature_names_out().tolist()
                        write_json(case_dir / "feature_names.json", names)
                        record["features"] = len(names)
                        record["cap_threshold_dollars"] = fitted.cap_threshold_
                        record["mae_dollars"] = float(mean_absolute_error(validation.price, prediction))
                        record["rmse_dollars"] = float(np.sqrt(mean_squared_error(validation.price, prediction)))
                        record["r2"] = float(r2_score(validation.price, prediction))
                        if not all(np.isfinite(record[k]) for k in ("mae_dollars", "rmse_dollars", "r2")):
                            raise ValueError("Nonfinite smoke metric")
                        pd.DataFrame({"id": validation.id, "actual_price": validation.price,
                                      "predicted_price": prediction, "residual": validation.price - prediction}).to_csv(
                            case_dir / "validation_predictions.csv", index=False, mode="x")
                        started = time.perf_counter()
                        repeated = clone(estimator).fit(train, train.price.to_numpy()).predict(validation)
                        record["repeat_fit_predict_seconds"] = time.perf_counter() - started
                        record["seeded_repeat_verified"] = bool(np.allclose(prediction, repeated, rtol=1e-8, atol=1e-8))
                        joblib.dump(fitted, case_dir / "model.joblib")
                        # Deserialize only the model just created by this workflow.
                        restored = joblib.load(case_dir / "model.joblib").predict(validation)
                        record["save_reload_verified"] = bool(np.allclose(prediction, restored, rtol=1e-10, atol=1e-10))
                        if family == "dummy" and not np.allclose(prediction, np.median(train.price), rtol=0, atol=1e-10):
                            raise ValueError("Dummy predictions do not equal the training-dollar median")
                        if not record["seeded_repeat_verified"] or not record["save_reload_verified"]:
                            raise ValueError("Repeat or serialization predictions changed")
                        record["status"] = "passed"
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                warning_records = [{"category": item.category.__name__, "message": str(item.message)} for item in caught]
                record["warnings"] = len(warning_records)
                record["convergence_warnings"] = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
                if record["convergence_warnings"]:
                    record.update(status="failed", error="Convergence warnings require resolution; see warnings.json")
                write_json(case_dir / "warnings.json", warning_records)
                write_json(case_dir / "result.json", record)
                records.append(record)
                print(f"{case_id}: {record['status']} ({record['warnings']} warnings)", flush=True)
    pd.DataFrame(records).to_csv(directory / "smoke_summary.csv", index=False, mode="x")
    write_json(directory / "smoke_cases.json", records)
    return records
