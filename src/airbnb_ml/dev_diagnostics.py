"""Development-only diagnostics for the CV-selected XGBoost model.

Uses out-of-fold predictions on the saved development folds (the test
partition is never opened) to show where the model errs, and XGBoost's
built-in SHAP values to show which features drive predictions and how the
room-type effect depends on borough.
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
import xgboost as xgb
from sklearn.model_selection import cross_val_predict
from threadpoolctl import threadpool_limits

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.evaluation.errors import add_price_band, grouped_errors
from airbnb_ml.features.definitions import get_feature_set
from airbnb_ml.models.registry import build_model
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.preprocessing.splits import development_cv
from airbnb_ml.training.search import PARAM_PREFIX

BOROUGH_ORDER = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]


def selected_model(config, selection_path):
    selected = json.loads(Path(selection_path).read_text())["families"]["xgboost"]
    case = replace(config, model="xgboost", target_transform=selected["target_transform"],
                   feature_set=selected["feature_set"], outlier_policy="none", outlier_quantile=None)
    model = build_model(case)
    model.set_params(**{PARAM_PREFIX + k: v for k, v in selected["params"].items()})
    return case, model, selected


def out_of_fold(model, development, folds, workers):
    y = development.price.to_numpy(float)
    predicted = cross_val_predict(model, development, y, cv=development_cv(development, folds), n_jobs=workers)
    frame = development[["id", "latitude", "longitude", "neighbourhood_group", "room_type"]].assign(
        actual=y, predicted=predicted)
    # Log-scale residual: positive means the model underpredicts the listing
    frame["log_residual"] = np.log1p(frame.actual) - np.log1p(frame.predicted)
    return add_price_band(frame)


def shap_by_raw_feature(model, development, feature_set, *, sample_rows, seed, workers):
    """Sum one-hot SHAP columns back to their raw feature (values are in log1p-price units).

    The model is fit on all development rows; exact TreeSHAP is costly for deep
    trees, so contributions are computed on a fixed random sample of rows.
    """
    pipeline = model.fit(development, development.price.to_numpy(float)).estimator_.regressor_
    sample = development.sample(n=min(sample_rows, len(development)), random_state=seed)
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    X = pipeline[:-1].transform(sample)
    booster = pipeline.named_steps["model"].get_booster()
    booster.set_param({"nthread": workers})
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    columns = get_feature_set(feature_set).columns
    owners = np.array([owning_feature(n, columns) for n in names])
    raw = {column: contribs[:, owners == column].sum(axis=1) for column in columns}
    return pd.DataFrame(raw, index=sample.index), sample


def owning_feature(name, columns):
    """Raw feature an encoded column belongs to.

    The longest matching name wins, so neighbourhood_group_Bronx belongs to
    neighbourhood_group only and is not also counted under neighbourhood.
    """
    tail = name.split("__", 1)[1]
    hits = [c for c in columns if tail == c or tail.startswith(c + "_") or tail == f"missingindicator_{c}"]
    if not hits:
        raise ValueError(f"Encoded column {name!r} matches no raw feature")
    return max(hits, key=len)


def plot_price_band(frame, path):
    table = frame.groupby("price_band", observed=True).agg(
        median_actual=("actual", "median"), median_predicted=("predicted", "median"), rows=("actual", "size"))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table.median_actual, 0.4, label="Actual (median)", color="#9ab")
    ax.bar(x + 0.2, table.median_predicted, 0.4, label="Predicted (median)", color="#2a6f97")
    ax.set_xticks(x, [f"${b}\n(n={n:,})" for b, n in zip(table.index, table.rows)], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Nightly price (USD, log scale)")
    ax.set_xlabel("Actual price band")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_error_map(frame, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    hb = ax.hexbin(frame.longitude, frame.latitude, C=frame.log_residual, reduce_C_function=np.mean,
                   gridsize=45, mincnt=15, cmap="RdBu", vmin=-0.3, vmax=0.3)
    fig.colorbar(hb, ax=ax, shrink=0.75, label="Mean log residual\n(+ underpredicted, - overpredicted)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1 / np.cos(np.deg2rad(40.7)))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_shap_importance(shap, path):
    importance = shap.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.barh(importance.index, importance.values, color="#2a6f97")
    ax.set_xlabel("Mean |SHAP| (log1p price units)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return importance.sort_values(ascending=False)


def room_type_by_borough(shap, development):
    """Mean room-type SHAP per borough; similar values mean the effect is roughly multiplicative (same % everywhere)."""
    table = (pd.DataFrame({"borough": development.neighbourhood_group, "room_type": development.room_type,
                           "room_type_shap": shap.room_type})
             .groupby(["room_type", "borough"]).room_type_shap.agg(["mean", "size"]).reset_index())
    # exp(shap) - 1 approximates the percent effect on price
    table["approx_pct_effect"] = 100 * (np.exp(table["mean"]) - 1)
    return table


def plot_room_type_by_borough(table, path):
    pivot = table.pivot(index="borough", columns="room_type", values="approx_pct_effect").reindex(BOROUGH_ORDER)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    pivot.plot.bar(ax=ax, width=0.8, color=["#2a6f97", "#9ab", "#d08c60"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Room-type effect on price (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=0, labelsize=8)
    ax.legend(title="", frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Passed Phase 1 prepared_config.json")
    parser.add_argument("--selection", type=Path, default=Path("reports/phase4/selection.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shap-rows", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=Path("reports/phase4/dev_diagnostics"))
    args = parser.parse_args(argv)

    root = Path.cwd()
    config = ExperimentConfig.load(args.config, root)
    development, _ = load_development(root, config)
    case, model, selected = selected_model(config, args.selection)
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        frame = out_of_fold(model, development, config.cv_folds, args.workers)
        shap, shap_rows = shap_by_raw_feature(model, development, case.feature_set,
                                              sample_rows=args.shap_rows, seed=config.seed, workers=args.workers)

    for group in ("neighbourhood_group", "room_type", "price_band"):
        grouped_errors(frame, group).to_csv(out / f"oof_errors_by_{group}.csv", index=False)
    plot_price_band(frame, out / "figures" / "price_band_compression.png")
    plot_error_map(frame, out / "figures" / "error_map.png")
    importance = plot_shap_importance(shap, out / "figures" / "shap_importance.png")
    importance.rename("mean_abs_shap").to_csv(out / "shap_importance.csv")
    interaction = room_type_by_borough(shap, shap_rows)
    interaction.to_csv(out / "room_type_effect_by_borough.csv", index=False)
    plot_room_type_by_borough(interaction, out / "figures" / "room_type_effect_by_borough.png")

    oof_mae = float((frame.actual - frame.predicted).abs().mean())
    summary = {"case_id": selected["case_id"], "oof_mae": oof_mae, "cv_mean_mae": selected["mean_mae"],
               "rows": len(frame), "shap_rows": len(shap_rows), "test_partition_read": False}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Out-of-fold MAE: {oof_mae:.2f} (CV mean in selection: {selected['mean_mae']:.2f})")
    for group in ("neighbourhood_group", "room_type", "price_band"):
        print(grouped_errors(frame, group).round(2).to_string(index=False), "\n")
    print("Mean |SHAP| by feature:\n" + importance.round(4).to_string(), "\n")
    print(interaction.round(2).to_string(index=False))
    print(f"\nOutputs in {out}/")


if __name__ == "__main__":
    main()
