"""Choose one configuration per family by mean development CV MAE."""

import numpy as np

LISTING_TIME_FEATURE_SETS = ("basic", "location", "geo")
RULE = ("Per family: lowest mean 5-fold development MAE among converged, uncapped cases whose feature set uses "
        "only information available when a listing is created (basic, location, geo). Review and availability "
        "sets are reported as ablations and are not selectable; capped-target cases are likewise reported as an "
        "ablation and are not selectable. First record wins ties. Test data is not used.")


def select(records: list[dict]) -> dict:
    families = {}
    for family in dict.fromkeys(r["model"] for r in records):
        valid = [r for r in records if r["model"] == family and r["convergence_warnings"] == 0
                 and r["feature_set"] in LISTING_TIME_FEATURE_SETS and r["outlier_policy"] == "none"]
        if not valid:
            raise ValueError(f"No converged uncapped listing-time case for family {family}")
        best = min(valid, key=lambda r: r["mean_mae"])
        families[family] = {k: v for k, v in best.items() if k != "candidates"}
    ranking = sorted(({"model": f, "mean_mae": r["mean_mae"], "std_mae": r["std_mae"]} for f, r in families.items()),
                     key=lambda r: r["mean_mae"])
    top = ranking[0]
    threshold = top["mean_mae"] + top["std_mae"] / np.sqrt(len(families[top["model"]]["fold_mae"]))
    return {"schema_version": 1, "selection_rule": RULE, "families": families, "ranking": ranking,
            "within_one_se_of_best": [r["model"] for r in ranking if r["mean_mae"] <= threshold],
            "team_approved": False}
