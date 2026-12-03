"""Information-set and outlier-cap ablations with tuned location parameters held fixed."""

from dataclasses import replace

import numpy as np

from airbnb_ml.training.search import case_id, evaluate_params

ABLATION_FEATURE_SETS = ("basic", "location", "location_reviews", "location_availability", "full")


def ablate(config, params, development, *, profile="standard") -> list[dict]:
    variants = [replace(config, feature_set=name, outlier_policy="none", outlier_quantile=None)
                for name in ABLATION_FEATURE_SETS]
    variants.append(replace(config, feature_set="location", outlier_policy="train_quantile_cap", outlier_quantile=0.99))
    records = [{"case_id": case_id(v), "model": v.model, "target_transform": v.target_transform,
                "feature_set": v.feature_set, "outlier_policy": v.outlier_policy,
                "outlier_quantile": v.outlier_quantile, "profile": profile, "params": dict(params),
                **evaluate_params(v, params, development, profile)} for v in variants]
    reference = np.array(records[1]["fold_mae"])            # location, uncapped
    for record in records:
        delta = np.array(record["fold_mae"]) - reference
        record.update(delta_vs_location_fold_mae=delta.tolist(), mean_delta_vs_location=float(delta.mean()),
                      folds_improved=int((delta < 0).sum()))
    return records
