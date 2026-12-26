"""Evaluation: confusion-matrix metrics, ROC/AUC and plotting."""

from .metrics import (
    compute_metrics,
    confusion_matrix,
    macro_f1_from_confusion,
    roc_curves,
)

__all__ = ["compute_metrics", "confusion_matrix", "macro_f1_from_confusion", "roc_curves"]
