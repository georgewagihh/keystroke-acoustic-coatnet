"""High-DPI plots: confusion matrix, OvR ROC curves and training curves."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..utils.io import ensure_dir  # noqa: E402

DEFAULT_DPI = 300


def _finish(fig: plt.Figure, path: str | Path, dpi: int) -> Path:
    destination = Path(path)
    ensure_dir(destination.parent)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    path: str | Path,
    title: str = "Confusion matrix",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Save a confusion-matrix heat map (counts are printed for <= 20 classes)."""
    num_classes = cm.shape[0]
    side = max(6.0, min(22.0, num_classes * 0.26))
    fig, ax = plt.subplots(figsize=(side, side))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted key")
    ax.set_ylabel("True key")
    ticks = np.arange(num_classes)
    font = 4 if num_classes > 50 else 6 if num_classes > 20 else 9
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=font)
    ax.set_yticklabels(class_names, fontsize=font)
    if num_classes <= 20:
        threshold = cm.max() / 2 if cm.max() > 0 else 0
        for row in range(num_classes):
            for col in range(num_classes):
                ax.text(col, row, int(cm[row, col]), ha="center", va="center", fontsize=8,
                        color="white" if cm[row, col] > threshold else "black")
    return _finish(fig, path, dpi)


def plot_roc(
    curves: dict[str, Any],
    path: str | Path,
    title: str = "One-vs-rest ROC",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Save micro/macro ROC curves with the per-class curves drawn faintly behind them."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for entry in curves["per_class"]:
        if entry is not None:
            ax.plot(entry["fpr"], entry["tpr"], color="lightgray", linewidth=0.6, zorder=1)
    micro, macro = curves["micro"], curves["macro"]
    ax.plot(micro["fpr"], micro["tpr"], color="tab:blue", linewidth=2.2, zorder=3,
            label=f"micro-average (AUC = {micro['auc']:.4f})")
    ax.plot(macro["fpr"], macro["tpr"], color="tab:red", linewidth=2.2, linestyle="--", zorder=4,
            label=f"macro-average (AUC = {macro['auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="black", linewidth=1, linestyle=":", zorder=2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    return _finish(fig, path, dpi)


def _plot_history(
    history: Sequence[dict[str, Any]],
    train_key: str,
    val_key: str,
    ylabel: str,
    title: str,
    path: str | Path,
    dpi: int,
) -> Path:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row[train_key] for row in history], label="train", linewidth=1.6)
    ax.plot(epochs, [row[val_key] for row in history], label="validation", linewidth=1.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _finish(fig, path, dpi)


def plot_accuracy_curves(
    history: Sequence[dict[str, Any]], path: str | Path, title: str = "Accuracy",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Train/validation accuracy per epoch."""
    return _plot_history(history, "train_acc", "val_acc", "Accuracy", title, path, dpi)


def plot_loss_curves(
    history: Sequence[dict[str, Any]], path: str | Path, title: str = "Loss",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Train/validation cross-entropy loss per epoch."""
    return _plot_history(history, "train_loss", "val_loss", "Cross-entropy loss", title, path, dpi)
