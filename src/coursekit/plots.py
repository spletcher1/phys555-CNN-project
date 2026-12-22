"""Standard figures for the fly-sorting project. Supplied by the course; do not edit.

Each function takes one of the standard tables or dictionaries described in
API_CONTRACT.md, draws it, and returns the matplotlib Figure. Pass
`save_as="results/some_name.png"` to also write the figure to disk.

Nothing here computes a metric. These functions only draw what your `flysort`
functions computed. If a function complains about a missing column, your
package is not returning what the contract asks for.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Colors. Sex keeps the same color in every figure: male blue, female orange.
MALE, FEMALE = "#257de0", "#f47230"
TRAIN, VALIDATION = "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def _need(table: pd.DataFrame, columns: list[str], what: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise ValueError(
            f"{what} is missing column(s) {missing}. It has {list(table.columns)}. "
            "See API_CONTRACT.md for the columns each function must return."
        )


def _tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _finish(fig, save_as):
    fig.tight_layout()
    if save_as:
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_as, dpi=150, bbox_inches="tight")
    return fig


def learning_curves(history: pd.DataFrame, best_epoch: int | None = None, title: str = "", save_as: str | None = None):
    """Loss and accuracy against epoch, for training and validation.

    `history` is the table returned by flysort.train_model()["history"].
    `best_epoch` marks the epoch whose weights were kept.
    """
    _need(history, ["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"], "The training history")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    panels = [("loss", "Loss", "train_loss", "val_loss"), ("accuracy", "Accuracy", "train_accuracy", "val_accuracy")]
    for ax, (_, ylabel, train_col, val_col) in zip(axes, panels):
        ax.plot(history["epoch"], history[train_col], color=TRAIN, linewidth=2, label="training")
        ax.plot(history["epoch"], history[val_col], color=VALIDATION, linewidth=2, label="validation")
        if best_epoch is not None:
            ax.axvline(best_epoch, color=MUTED, linewidth=1, linestyle=":")
            ax.annotate(f"kept: epoch {best_epoch}", xy=(best_epoch, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        if ylabel == "Accuracy":
            ax.set_ylim(0, 1.02)
        _tidy(ax)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    if title:
        fig.suptitle(title, fontsize=11, color=INK)
    return _finish(fig, save_as)


def confusion(evaluation: dict, title: str = "", save_as: str | None = None):
    """The 2 x 2 table of true sex against called sex.

    `evaluation` is the dictionary returned by flysort.evaluate(). Its
    "confusion" entry has four counts: MM, MF, FM, FF, where the first letter
    is the true sex and the second is what the model called.
    """
    c = evaluation.get("confusion", {})
    missing = [k for k in ("MM", "MF", "FM", "FF") if k not in c]
    if missing:
        raise ValueError(f"evaluation['confusion'] is missing {missing}. See API_CONTRACT.md.")
    counts = np.array([[c["MM"], c["MF"]], [c["FM"], c["FF"]]], dtype=float)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=max(counts.max(), 1) * 1.25)
    for i in range(2):
        for j in range(2):
            share = counts[i, j] / counts[i].sum() if counts[i].sum() else 0
            dark = counts[i, j] > 0.55 * counts.max()
            ax.text(j, i, f"{int(counts[i, j])}\n{100 * share:.0f}% of row", ha="center", va="center",
                    fontsize=10, color="#ffffff" if dark else INK)
    ax.set_xticks([0, 1], ["called male", "called female"])
    ax.set_yticks([0, 1], ["truly male", "truly female"])
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title or "Confusion matrix (images)", fontsize=10, color=INK)
    return _finish(fig, save_as)


def roc(roc_points: pd.DataFrame, auc: float | None = None, title: str = "", save_as: str | None = None):
    """The ROC curve. `roc_points` is the table returned by flysort.roc_points()."""
    _need(roc_points, ["false_positive_rate", "true_positive_rate"], "The ROC table")
    fig, ax = plt.subplots(figsize=(4, 3.8))
    ax.plot([0, 1], [0, 1], color="#c2c2c2", linewidth=1, linestyle="--")
    ax.annotate("chance", xy=(0.62, 0.58), fontsize=8, color=MUTED, rotation=40)
    ax.plot(roc_points["false_positive_rate"], roc_points["true_positive_rate"], color=VALIDATION, linewidth=2)
    ax.set_xlabel("females wrongly called male (false positive rate)")
    ax.set_ylabel("males correctly called male (true positive rate)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    _tidy(ax)
    label = title or "ROC curve"
    ax.set_title(label + (f"   AUC = {auc:.3f}" if auc is not None else ""), fontsize=10, color=INK)
    return _finish(fig, save_as)


def probability_histogram(predictions: pd.DataFrame, title: str = "", save_as: str | None = None):
    """How sure is the model? p_male for truly male and truly female images.

    `predictions` needs the columns sex and p_male.
    """
    _need(predictions, ["sex", "p_male"], "The predictions table")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bins = np.linspace(0, 1, 26)
    for sex, color, name in (("M", MALE, "truly male"), ("F", FEMALE, "truly female")):
        ax.hist(predictions.loc[predictions["sex"] == sex, "p_male"], bins=bins, histtype="step", linewidth=2,
                color=color, label=name)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("model's probability that the fly is male (p_male)")
    ax.set_ylabel("images")
    _tidy(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center")
    ax.set_title(title or "Predicted probability, by true sex", fontsize=10, color=INK)
    return _finish(fig, save_as)


def coverage_curve(curve: pd.DataFrame, title: str = "", save_as: str | None = None):
    """Accuracy on the flies the model is willing to call, against how many it calls.

    `curve` is the table returned by flysort.coverage_curve(): coverage, accuracy.
    Read it right to left: at the far right the model calls every image.
    Moving left it declines the ones it is least sure of.
    """
    _need(curve, ["coverage", "accuracy"], "The coverage table")
    curve = curve.sort_values("coverage")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(curve["coverage"], curve["accuracy"], color=VALIDATION, linewidth=2)
    ax.set_xlabel("share of images the model calls (coverage)")
    ax.set_ylabel("accuracy on the images it calls")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(min(0.5, float(curve["accuracy"].min()) - 0.02), 1.005)
    _tidy(ax)
    ax.set_title(title or "Letting the model say 'unsure'", fontsize=10, color=INK)
    return _finish(fig, save_as)


def image_grid(image_paths, titles=None, ncols: int = 4, size: float = 3.2, save_as: str | None = None):
    """Show images in a grid. `titles`, if given, is one short string per image.

    The frames are large and the flies small, so the default is four big tiles per row.
    """
    image_paths = [Path(p) for p in image_paths]
    if not image_paths:
        print("No images to show.")
        return None
    nrows = int(np.ceil(len(image_paths) / ncols))
    probe = Image.open(image_paths[0])
    tile_height = size * probe.height / probe.width
    fig, axes = plt.subplots(nrows, ncols, dpi=130,
                             figsize=(ncols * size, nrows * (tile_height + (0.3 if titles is not None else 0.05))))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, path in enumerate(image_paths):
        axes[i].imshow(Image.open(path))
        if titles is not None:
            axes[i].set_title(str(titles[i]), fontsize=8, color=INK)
    return _finish(fig, save_as)

