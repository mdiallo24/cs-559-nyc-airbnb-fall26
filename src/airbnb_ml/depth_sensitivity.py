"""XGBoost max_depth sensitivity check on the saved development folds.

Holds every other tuned XGBoost parameter fixed at the Phase 4 selection and
varies only max_depth, to test whether the selected depth (10, the top of the
searched range) is limited by the search space. Development data only.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.training.search import evaluate_params

DEFAULT_DEPTHS = [6, 7, 8, 9, 10, 11, 12, 14, 16]


def score_depth(case, params, development, depth):
    # One thread per process so results do not depend on the number of workers
    with threadpool_limits(limits=1):
        scores = evaluate_params(case, {**params, "max_depth": depth}, development, "standard")
    return {"max_depth": depth, "mean_mae": scores["mean_mae"], "std_mae": scores["std_mae"],
            "se_mae": scores["std_mae"] / np.sqrt(len(scores["fold_mae"])),
            "fold_mae": scores["fold_mae"], "fit_seconds": scores["fit_seconds"]}


def plot(table, selected_depth, path):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar(table.max_depth, table.mean_mae, yerr=table.se_mae, marker="o", capsize=3, color="#2a6f97")
    ax.axvline(selected_depth, linestyle="--", color="gray", linewidth=1)
    ax.text(selected_depth + 0.15, ax.get_ylim()[1], "upper bound of\noriginal search",
            va="top", fontsize=8, color="gray")
    ax.set_xlabel("XGBoost max_depth")
    ax.set_ylabel("5-fold CV MAE (USD)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Passed Phase 1 prepared_config.json")
    parser.add_argument("--selection", type=Path, default=Path("reports/phase4/selection.json"))
    parser.add_argument("--depths", type=int, nargs="+", default=DEFAULT_DEPTHS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("reports/phase4/xgb_depth_sensitivity"))
    args = parser.parse_args(argv)

    root = Path.cwd()
    config = ExperimentConfig.load(args.config, root)
    development, _ = load_development(root, config)
    selected = json.loads(args.selection.read_text())["families"]["xgboost"]
    case = replace(config, model="xgboost", target_transform=selected["target_transform"],
                   feature_set=selected["feature_set"], outlier_policy="none", outlier_quantile=None)

    rows = Parallel(n_jobs=args.workers)(
        delayed(score_depth)(case, selected["params"], development, d) for d in args.depths)
    table = pd.DataFrame(rows).sort_values("max_depth").reset_index(drop=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table.drop(columns="fold_mae").to_csv(args.out / "depth_sensitivity.csv", index=False)
    best = table.loc[table.mean_mae.idxmin()]
    summary = {"case_id": selected["case_id"], "fixed_params": selected["params"],
               "selected_depth": selected["params"]["max_depth"],
               "best_depth": int(best.max_depth), "best_mean_mae": float(best.mean_mae),
               "rows": table.to_dict(orient="records")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(table, selected["params"]["max_depth"], args.out / "depth_sensitivity.png")

    print(table[["max_depth", "mean_mae", "se_mae", "fit_seconds"]].to_string(index=False))
    print(f"Best depth: {int(best.max_depth)} (MAE {best.mean_mae:.2f}). Outputs in {args.out}/")


if __name__ == "__main__":
    main()
