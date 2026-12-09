"""CPU tree estimators with explicit seeds and bounded parallelism."""

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


def ensemble_estimator(name, *, seed, n_jobs, profile):
    small = profile == "smoke"
    if name == "decision_tree":
        return DecisionTreeRegressor(random_state=seed, min_samples_leaf=2, max_depth=5 if small else None)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=32 if small else 200, random_state=seed,
                                     n_jobs=n_jobs, min_samples_leaf=2, max_depth=6 if small else None)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=32 if small else 200, random_state=seed,
                                         learning_rate=.05, max_depth=2 if small else 3,
                                         min_samples_leaf=3, subsample=.8, loss="squared_error")
    if name == "xgboost":
        return XGBRegressor(n_estimators=32 if small else 300, random_state=seed, n_jobs=n_jobs,
                            max_depth=3 if small else 4, learning_rate=.05,
                            subsample=.8, colsample_bytree=.8, min_child_weight=1,
                            reg_alpha=0., reg_lambda=1., objective="reg:squarederror",
                            eval_metric="mae", tree_method="hist", device="cpu", verbosity=0)
    raise ValueError(f"Unknown tree family: {name}")
