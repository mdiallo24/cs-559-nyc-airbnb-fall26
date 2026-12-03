"""Information-set and outlier-cap ablations with tuned location parameters held fixed."""

from dataclasses import replace

from joblib import Parallel, delayed
import numpy as np

from airbnb_ml.training.search import case_id, evaluate_params

ABLATION_FEATURE_SETS = ("basic", "location", "location_reviews", "location_availability", "full")


def _evaluate(variant, params, development, profile):
    # Module-level lookup so tests can replace evaluate_params; picklable for worker processes.
    return evaluate_params(variant, params, development, profile)


def reference_record(records: list[dict]) -> dict:
    """The uncapped `location` record that every ablation delta is measured against."""
    return next(r for r in records if r["feature_set"] == "location" and r["outlier_policy"] == "none")


def ablate(config, params, development, *, profile="standard", workers=1) -> list[dict]:
    variants = [replace(config, feature_set=name, outlier_policy="none", outlier_quantile=None)
                for name in ABLATION_FEATURE_SETS]
    variants.append(replace(config, feature_set="location", outlier_policy="train_quantile_cap", outlier_quantile=0.99))
    if workers == 1:
        scored = [_evaluate(v, params, development, profile) for v in variants]
    else:
        scored = Parallel(n_jobs=min(workers, len(variants)))(
            delayed(_evaluate)(v, params, development, profile) for v in variants)
    records = [{"case_id": case_id(v), "model": v.model, "target_transform": v.target_transform,
                "feature_set": v.feature_set, "outlier_policy": v.outlier_policy,
                "outlier_quantile": v.outlier_quantile, "profile": profile, "params": dict(params),
                **scores} for v, scores in zip(variants, scored)]
    reference = np.array(reference_record(records)["fold_mae"])
    for record in records:
        delta = np.array(record["fold_mae"]) - reference
        record.update(delta_vs_location_fold_mae=delta.tolist(), mean_delta_vs_location=float(delta.mean()),
                      folds_improved=int((delta < 0).sum()))
    return records
