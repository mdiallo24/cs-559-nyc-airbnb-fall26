"""Coefficient tables and raw-column permutation importance (associations, not causes)."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def linear_coefficients(fitted) -> pd.DataFrame:
    pipeline = fitted.estimator_.regressor_
    frame = pd.DataFrame({"feature": pipeline.named_steps["preprocess"].get_feature_names_out(),
                          "coefficient": np.ravel(pipeline.named_steps["model"].coef_)})
    return frame.reindex(frame.coefficient.abs().sort_values(ascending=False).index).reset_index(drop=True)


def raw_permutation_importance(fitted, X, y, columns, *, seed, n_repeats=5) -> pd.DataFrame:
    columns = list(columns)
    result = permutation_importance(fitted, X[columns], np.asarray(y, float), scoring="neg_mean_absolute_error",
                                    n_repeats=n_repeats, random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": columns, "mean_mae_increase": result.importances_mean,
                          "std": result.importances_std})
            .sort_values("mean_mae_increase", ascending=False).reset_index(drop=True))
