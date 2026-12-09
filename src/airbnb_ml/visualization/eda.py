"""Static development-only figures and tables; preserve all eligible prices."""

from pathlib import Path

import numpy as np
import pandas as pd

from airbnb_ml.features.definitions import get_feature_set
from airbnb_ml.provenance import write_json


def write_development_eda(development: pd.DataFrame, directory: Path) -> dict:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    tables, figures = directory / "tables", directory / "figures"
    tables.mkdir(exist_ok=False)
    figures.mkdir(exist_ok=False)
    price = development.price
    summary = {"partition": "development", "rows": len(development),
               "price_dollars": {str(k): float(v) for k, v in price.describe(percentiles=[.25, .5, .75, .99]).items()},
               "prices_above_500": int(price.gt(500).sum()), "prices_above_1000": int(price.gt(1000).sum()),
               "target_outliers_removed": 0, "test_features_or_targets_read": False}
    write_json(tables / "development_summary.json", summary)
    columns = ["price", *get_feature_set("full").numeric]
    development[columns].describe().T.to_csv(tables / "numeric_summary.csv", mode="x")
    missing = pd.DataFrame({"column": development.columns,
                            "missing_rows": development.isna().sum().to_numpy()})
    missing["missing_percent"] = 100 * missing.missing_rows / len(development)
    missing.to_csv(tables / "missingness.csv", index=False, mode="x")
    grouped = {}
    for column in ("neighbourhood_group", "room_type"):
        table = development.groupby(column, dropna=False).price.agg(
            rows="size", mean="mean", median="median", minimum="min", maximum="max",
            q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
        table.to_csv(tables / f"{column}.csv", mode="x")
        grouped[column] = table
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    axes[0].hist(price, bins=80, color="#236b8e")
    axes[0].set(title="All development prices", xlabel="Nightly listed price ($)", ylabel="Listings")
    axes[1].hist(price[price.le(500)], bins=50, color="#236b8e")
    axes[1].set(title=f"Display only: ≤ $500\n{summary['prices_above_500']:,} higher prices omitted here",
                xlabel="Nightly listed price ($)", ylabel="Listings")
    axes[2].hist(np.log1p(price), bins=60, color="#236b8e")
    axes[2].set(title="All prices on log1p scale", xlabel="log(1 + nightly price in $)", ylabel="Listings")
    fig.suptitle("Development partition only • all positive prices retained for modeling")
    fig.savefig(figures / "price_distributions.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for axis, (column, table) in zip(axes, grouped.items()):
        positions = np.arange(len(table))
        axis.bar(positions, table["median"], color="#236b8e")
        axis.errorbar(positions, table["median"],
                      yerr=np.vstack((table["median"] - table.q25, table.q75 - table["median"])),
                      fmt="none", ecolor="#172d3e", capsize=4)
        axis.set_xticks(positions, [f"{label}\nn={count:,}" for label, count in zip(table.index, table.rows)])
        axis.set(ylabel="Nightly price ($)", title=f"{column.replace('_', ' ').title()}: median and IQR")
        axis.tick_params(axis="x", labelsize=8)
    fig.suptitle("Development partition only • summaries include the full positive price range")
    fig.savefig(figures / "borough_room_type.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    visible = missing.loc[missing.missing_rows.gt(0)].sort_values("missing_rows")
    if len(visible):
        axis.barh(visible.column, visible.missing_rows, color="#236b8e")
    else:
        axis.text(.5, .5, "No missing values", ha="center", transform=axis.transAxes)
    axis.set(xlabel="Missing development rows", title="Development missingness before preprocessing")
    fig.savefig(figures / "missingness.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    scatter = axis.scatter(development.longitude, development.latitude, c=price, s=3,
                           alpha=.6, cmap="viridis", norm=LogNorm(vmin=price.min(), vmax=price.max()), rasterized=True)
    axis.set(xlabel="Longitude", ylabel="Latitude", title="Development listings • nightly prices ($, log color scale)")
    axis.set_aspect(1 / np.cos(np.deg2rad(40.7)))
    fig.colorbar(scatter, ax=axis, label="Nightly listed price ($)")
    fig.savefig(figures / "location_map.png", dpi=160)
    plt.close(fig)
    return summary
