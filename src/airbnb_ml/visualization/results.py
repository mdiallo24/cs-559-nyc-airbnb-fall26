"""Held-out diagnostic figures (headless)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, directory: Path, name: str) -> str:
    (directory / "figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / "figures" / name, dpi=150)
    plt.close(fig)
    return f"figures/{name}"


def write_result_figures(predictions, importance, directory: Path) -> list[str]:
    models = list(dict.fromkeys(predictions.model))
    best = predictions[predictions.model == models[0]]
    paths = []

    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        part = predictions[predictions.model == model]
        low = max(1.0, float(part[["actual", "predicted"]].min().min()))
        high = float(part[["actual", "predicted"]].max().max())
        ax.scatter(part.actual, part.predicted.clip(lower=1.0), s=3, alpha=.3)
        ax.plot([low, high], [low, high], color="black", lw=1)
        ax.set(xscale="log", yscale="log", title=model, xlabel="Actual ($)", ylabel="Predicted ($)")
    paths.append(_save(fig, directory, "predicted_vs_actual.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    groups = sorted(best.neighbourhood_group.unique())
    residual = best.actual - best.predicted
    ax.boxplot([residual[best.neighbourhood_group == g] for g in groups], showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1), groups)
    ax.axhline(0, color="black", lw=1)
    ax.set(title=f"Residuals by borough ({models[0]})", ylabel="Actual - predicted ($)")
    paths.append(_save(fig, directory, "residuals_by_borough.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    (predictions.assign(error=(predictions.actual - predictions.predicted).abs())
     .pivot_table(index="room_type", columns="model", values="error", aggfunc="mean")[models].plot.bar(ax=ax))
    ax.set(ylabel="MAE ($)", title="MAE by room type")
    paths.append(_save(fig, directory, "mae_by_room_type.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = importance.iloc[::-1]
    ax.barh(ordered.feature, ordered.mean_mae_increase, xerr=ordered["std"])
    ax.set(xlabel="MAE increase when permuted ($)", title=f"Permutation importance ({models[0]})")
    paths.append(_save(fig, directory, "permutation_importance.png"))
    return paths
