"""Development-only Phase 2 EDA and shared preprocessing verification.

Usage: python -m airbnb_ml.explore --config <Phase-1-run>/prepared_config.json
"""

import argparse
from dataclasses import asdict
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse

from airbnb_ml.config import ExperimentConfig, FEATURE_SETS
from airbnb_ml.features.definitions import FORBIDDEN_FEATURES, get_feature_set
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.preprocessing.pipelines import build_preprocessor, to_dense
from airbnb_ml.preprocessing.splits import development_cv
from airbnb_ml.provenance import initialize_run, sha256, write_json
from airbnb_ml.visualization.eda import write_development_eda


def _matrix_stats(matrix):
    values = matrix.data if sparse.issparse(matrix) else matrix
    if not np.isfinite(values).all():
        raise ValueError("Preprocessing produced nonfinite values")
    allocated = (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
                 if sparse.issparse(matrix) else matrix.nbytes)
    return {"storage_bytes": int(allocated), "dense_bytes": int(np.prod(matrix.shape) * matrix.dtype.itemsize),
            "sparse": bool(sparse.issparse(matrix))}


def verify_preprocessing(development, directory):
    records = []
    names_dir = directory / "feature_names"
    names_dir.mkdir(exist_ok=False)
    for name in sorted(FEATURE_SETS):
        spec = get_feature_set(name)
        if set(spec.columns) & FORBIDDEN_FEATURES:
            raise ValueError("Forbidden feature in registry")
        for scaled in (True, False):
            for fold, (train, validation) in enumerate(development_cv(development).split()):
                preprocessor = build_preprocessor(name, scale_numeric=scaled)
                train_x = preprocessor.fit_transform(development.iloc[train])
                valid_x = preprocessor.transform(development.iloc[validation])
                names = preprocessor.get_feature_names_out().tolist()
                if train_x.shape[1] != valid_x.shape[1] or len(names) != train_x.shape[1]:
                    raise ValueError("Training/validation feature dimensions do not match")
                selected = preprocessor.named_steps["features"].transform(development.iloc[train])
                expected_medians = [float(selected[c].median()) if selected[c].notna().any() else 0.0
                                    for c in spec.numeric]
                numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
                if not np.allclose(numeric.named_steps["impute"].statistics_, expected_medians):
                    raise ValueError("Imputation statistics do not match training rows")
                if scaled and numeric.named_steps["scale"].n_samples_seen_ != len(train):
                    raise ValueError("Scaler did not fit on exactly the training rows")
                train_stats, valid_stats = _matrix_stats(train_x), _matrix_stats(valid_x)
                to_dense(valid_x[:32], max_bytes=1024 * 1024)
                label = f"{name}__{'scaled' if scaled else 'unscaled'}__fold{fold}"
                write_json(names_dir / f"{label}.json", names)
                records.append({
                    "feature_set": name, "scale_numeric": scaled, "fold": fold,
                    "training_rows": len(train), "validation_rows": len(validation), "features": len(names),
                    "train_storage_bytes": train_stats["storage_bytes"], "train_dense_bytes": train_stats["dense_bytes"],
                    "validation_storage_bytes": valid_stats["storage_bytes"], "validation_dense_bytes": valid_stats["dense_bytes"],
                    "sparse": train_stats["sparse"] and valid_stats["sparse"],
                    "training_medians_verified": True, "dense_conversion_rows_checked": min(32, len(validation)),
                    "feature_names_sha256": sha256(names_dir / f"{label}.json"),
                })
    table = pd.DataFrame(records)
    table.to_csv(directory / "preprocessing_checks.csv", index=False, mode="x")
    summaries = []
    for (name, scaled), group in table.groupby(["feature_set", "scale_numeric"]):
        summaries.append({"feature_set": name, "scale_numeric": bool(scaled), "folds_verified": len(group),
                          "features_min": int(group.features.min()), "features_max": int(group.features.max()),
                          "max_train_storage_bytes": int(group.train_storage_bytes.max()),
                          "max_train_dense_bytes": int(group.train_dense_bytes.max()),
                          "all_outputs_sparse": bool(group["sparse"].all()),
                          "validation_rows_total": int(group.validation_rows.sum())})
    write_json(directory / "preprocessing_summary.json", summaries)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Use a passed Phase 1 prepared_config.json")
    parser.add_argument("--run-id", help="Unique run label; existing files are never overwritten")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        config = ExperimentConfig.load(args.config, root)
        development, inputs = load_development(root, config)
        directory = initialize_run(root, config, args.run_id, stage="phase2_development_eda")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Exploration could not start: {exc}\n")
    print(f"Run directory: {directory.relative_to(root)}", flush=True)
    try:
        write_json(directory / "development_inputs.json", inputs)
        write_json(directory / "feature_sets.json", {name: asdict(get_feature_set(name)) for name in sorted(FEATURE_SETS)})
        write_json(directory / "environment.json", {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
        })
        # Plotting stays headless, with writable local caches even in a sandbox.
        with tempfile.TemporaryDirectory(prefix="airbnb-phase2-") as cache:
            keys = ("MPLCONFIGDIR", "XDG_CACHE_HOME", "MPLBACKEND")
            previous = {key: os.environ.get(key) for key in keys}
            os.environ.update(MPLCONFIGDIR=cache, XDG_CACHE_HOME=cache, MPLBACKEND="Agg")
            try:
                summary = write_development_eda(development, directory)
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        checks = verify_preprocessing(development, directory)
        if inputs != {name: sha256(root / name) for name in inputs}:
            raise ValueError("Phase 1 development inputs changed during exploration")
        outputs = {p.relative_to(directory).as_posix(): sha256(p)
                   for p in sorted(directory.rglob("*")) if p.is_file()}
        write_json(directory / "result.json", {
            "status": "passed", "stage": "phase2_development_eda", "development_rows": summary["rows"],
            "feature_sets_verified": len(FEATURE_SETS), "fold_preprocessing_checks": sum(item["folds_verified"] for item in checks),
            "test_features_read": False, "test_targets_read": False, "test_metrics_read": False,
            "airbnb_models_trained": False, "test_set_status": config.test_set_status,
            "preprocessing_fit_scope": "each saved development training fold only; fitted transformers discarded",
            "outputs_sha256": outputs,
        })
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Phase 2 failed: {exc}", file=sys.stderr)
        return 1
    print(f"Phase 2 passed: {len(development)} development rows, four figures, {sum(item['folds_verified'] for item in checks)} fold-local preprocessing checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
