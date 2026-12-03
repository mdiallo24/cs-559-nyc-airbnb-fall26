"""Held-out diagnostic figures (headless)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, directory: Path, name: str) -> str:
    (directory / "figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / "figures" / name, dpi=150)
    plt.close(fig)
    return f"figures/{name}"


def write_result_figures(predictions, importance, directory: Path, best: str | None = None) -> list[str]:
    """`best` is the model analysed in depth (the cross-validation choice); default: first model in `predictions`."""
    models = list(dict.fromkeys(predictions.model))
    if best is not None:
        models = [best] + [m for m in models if m != best]
    best = predictions[predictions.model == models[0]]
    label = f"{models[0]}, CV-selected" if best is not None else models[0]
    paths = []

    columns = min(3, len(models))
    rows = -(-len(models) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.4 * rows), squeeze=False,
                             sharex=True, sharey=True)
    low = max(1.0, float(predictions[["actual", "predicted"]].min().min()))
    high = float(predictions[["actual", "predicted"]].max().max())
    for ax, model in zip(axes.flat, models):
        part = predictions[predictions.model == model]
        ax.scatter(part.actual, part.predicted.clip(lower=1.0), s=3, alpha=.3, rasterized=True)
        ax.plot([low, high], [low, high], color="black", lw=1)
        ax.set(xscale="log", yscale="log", title=model)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    fig.supxlabel("Actual price ($, log scale)")
    fig.supylabel("Predicted price ($, log scale)")
    paths.append(_save(fig, directory, "predicted_vs_actual.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    groups = sorted(best.neighbourhood_group.unique())
    residual = best.actual - best.predicted
    ax.boxplot([residual[best.neighbourhood_group == g] for g in groups], showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1), groups)
    ax.axhline(0, color="black", lw=1)
    ax.set(title=f"Residuals by borough ({label})", ylabel="Actual - predicted ($)")
    paths.append(_save(fig, directory, "residuals_by_borough.png"))

    fig, ax = plt.subplots(figsize=(9, 4))
    (predictions.assign(error=(predictions.actual - predictions.predicted).abs())
     .pivot_table(index="room_type", columns="model", values="error", aggfunc="mean")[models].plot.bar(ax=ax))
    ax.set(xlabel="", ylabel="MAE ($)", title="MAE by room type")
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(title="Model", loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
    paths.append(_save(fig, directory, "mae_by_room_type.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = importance.iloc[::-1]
    ax.barh(ordered.feature, ordered.mean_mae_increase, xerr=ordered["std"])
    ax.set(xlabel="MAE increase when permuted ($)", title=f"Permutation importance ({label})")
    paths.append(_save(fig, directory, "permutation_importance.png"))
    return paths
