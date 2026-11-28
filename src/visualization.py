"""Small comparison plots saved next to the run."""

from pathlib import Path

import matplotlib.pyplot as plt

from src.data import DATASET_ORDER, LANGUAGE_ORDER


def save_figure(fig, name, run_dir):
    figure_dir = Path(run_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = figure_dir / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_comparison(metrics, run_dir, value="rmse_va"):
    pivot = metrics.pivot_table(index="dataset", columns="head", values=value, aggfunc="mean").reindex(DATASET_ORDER)
    axis = pivot.plot.bar(figsize=(12, 4), rot=45)
    axis.set_ylabel(value)
    axis.set_title("Development comparison")
    return save_figure(axis.figure, f"comparison_{value}.png", run_dir)


def plot_head_comparison(results, value="rmse_va"):
    return plot_comparison(results["per_dataset"], results["run_dir"], value=value)


def plot_history(history, run_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for label, part in history.groupby(["head", "seed"]):
        for axis, column in zip(axes, ("train_loss", "dev_macro_rmse")):
            axis.plot(part.epoch, part[column], label=str(label))
            axis.set_title(column)
            axis.set_xlabel("Epoch")
    axes[1].legend(fontsize=7)
    return save_figure(fig, "head_learning_curves.png", run_dir)


def plot_distributions(detail, run_dir):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.5), sharex=True)
    for index, dataset in enumerate(DATASET_ORDER):
        axis = axes[index // 5, index % 5]
        part = detail[detail["dataset"] == dataset]
        axis.hist(part["gold_a"], bins=12, range=(1, 9), alpha=0.55, label="gold A")
        axis.hist(part["pred_a_rounded"], bins=12, range=(1, 9), alpha=0.55, label="pred A")
        axis.set_title(dataset.replace("_", "\n"), fontsize=8)
    axes[0, 0].legend(fontsize=7)
    return save_figure(fig, "arousal_by_dataset.png", run_dir)


def plot_mixing_matrix(matrix, run_dir):
    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    axis.set_xticks(range(len(LANGUAGE_ORDER)), list(LANGUAGE_ORDER), rotation=45)
    axis.set_yticks(range(len(LANGUAGE_ORDER)), list(LANGUAGE_ORDER))
    axis.set_title("H4 trained mixing weights")
    fig.colorbar(image, ax=axis, fraction=0.046)
    return save_figure(fig, "h4_mixing_matrix.png", run_dir)
