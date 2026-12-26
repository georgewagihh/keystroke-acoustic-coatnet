"""Multi-class metrics from the confusion matrix (paper Section 4.1) plus ROC/AUC.

All six paper metrics are computed from one-vs-rest (OvR) TP/FP/TN/FN counts:

* Accuracy       = trace(CM) / total
* Precision      = TP / (TP + FP)            (PPV)
* Recall         = TP / (TP + FN)            (sensitivity, TPR)
* F1             = 2TP / (2TP + FP + FN)
* Specificity    = TN / (TN + FP)            (TNR)
* Fall-out       = 1 - Specificity           (FPR)

Precision, recall, F1, specificity and fall-out are reported both macro-averaged (mean over
classes that occur in the targets) and support-weighted. Paper Table 7 lists recall equal to
accuracy in every row, which is the signature of support-weighted averaging, so the Table 7
comparison uses the weighted variants.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_curve

from ..config import PAPER_BENCHMARKS_PATH
from ..utils.io import load_json

# (paper Table 7 column, key in compute_metrics output)
PAPER_METRIC_MAP: tuple[tuple[str, str], ...] = (
    ("accuracy", "accuracy"),
    ("precision", "precision_weighted"),
    ("recall", "recall_weighted"),
    ("f1", "f1_weighted"),
    ("specificity", "specificity_weighted"),
)
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "specificity": "Specificity",
}


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    """Return the ``(C, C)`` confusion matrix with rows = true class, columns = predicted."""
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size and min(true.min(), pred.min()) < 0:
        raise ValueError("Class indices out of range")
    if true.size and max(true.max(), pred.max()) >= num_classes:
        raise ValueError("Class indices out of range")
    flat = np.bincount(true * num_classes + pred, minlength=num_classes * num_classes)
    return flat.reshape(num_classes, num_classes)


def ovr_counts(cm: np.ndarray) -> dict[str, np.ndarray]:
    """One-vs-rest TP, FP, FN and TN per class."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _safe_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def per_class_metrics(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class precision, recall, F1, specificity, fall-out and support."""
    c = ovr_counts(cm)
    precision = _safe_div(c["tp"], c["tp"] + c["fp"])
    recall = _safe_div(c["tp"], c["tp"] + c["fn"])
    f1 = _safe_div(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])
    specificity = _safe_div(c["tn"], c["tn"] + c["fp"])
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "fallout": 1.0 - specificity,
        "support": cm.sum(axis=1).astype(np.int64),
    }


def macro_f1_from_confusion(cm: np.ndarray) -> float:
    """Macro F1 over classes present in the targets (cheap enough to call every epoch)."""
    per_class = per_class_metrics(cm)
    present = per_class["support"] > 0
    return float(per_class["f1"][present].mean()) if present.any() else 0.0


def _macro(values: np.ndarray, support: np.ndarray) -> float:
    present = support > 0
    return float(values[present].mean()) if present.any() else 0.0


def _weighted(values: np.ndarray, support: np.ndarray) -> float:
    total = support.sum()
    return float((values * support).sum() / total) if total > 0 else 0.0


def roc_curves(y_true: Sequence[int], y_prob: np.ndarray, num_classes: int) -> dict[str, Any]:
    """One-vs-rest ROC curves: per class, micro-average and interpolated macro-average."""
    true = np.asarray(y_true, dtype=np.int64)
    onehot = np.eye(num_classes, dtype=np.int64)[true]
    per_class: list[dict[str, Any] | None] = []
    for cls in range(num_classes):
        positives = int(onehot[:, cls].sum())
        if positives == 0 or positives == len(true):
            per_class.append(None)
            continue
        fpr, tpr, _ = roc_curve(onehot[:, cls], y_prob[:, cls])
        per_class.append({"fpr": fpr, "tpr": tpr, "auc": float(sk_auc(fpr, tpr))})
    micro_fpr, micro_tpr, _ = roc_curve(onehot.ravel(), y_prob.ravel())
    grid = np.linspace(0.0, 1.0, 1001)
    valid = [c for c in per_class if c is not None]
    macro_tpr = np.mean([np.interp(grid, c["fpr"], c["tpr"]) for c in valid], axis=0)
    return {
        "per_class": per_class,
        "micro": {"fpr": micro_fpr, "tpr": micro_tpr, "auc": float(sk_auc(micro_fpr, micro_tpr))},
        "macro": {"fpr": grid, "tpr": macro_tpr, "auc": float(sk_auc(grid, macro_tpr))},
    }


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
    y_prob: np.ndarray | None = None,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute all Section 4.1 metrics (and AUCs when probabilities are given).

    Returns a JSON-serializable dictionary of fractions in ``[0, 1]``.
    """
    cm = confusion_matrix(y_true, y_pred, num_classes)
    per_class = per_class_metrics(cm)
    support = per_class["support"]
    result: dict[str, Any] = {
        "num_samples": int(cm.sum()),
        "num_classes": num_classes,
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
    }
    for name in ("precision", "recall", "f1", "specificity", "fallout"):
        result[f"{name}_macro"] = _macro(per_class[name], support)
        result[f"{name}_weighted"] = _weighted(per_class[name], support)

    names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
    per_class_rows: dict[str, dict[str, float]] = {}
    per_class_auc: list[float | None] = [None] * num_classes
    if y_prob is not None:
        curves = roc_curves(y_true, y_prob, num_classes)
        per_class_auc = [c["auc"] if c is not None else None for c in curves["per_class"]]
        valid = [a for a in per_class_auc if a is not None]
        result["micro_auc"] = curves["micro"]["auc"]
        result["macro_auc"] = float(np.mean(valid)) if valid else None
        result["macro_auc_interpolated"] = curves["macro"]["auc"]
    for index, name in enumerate(names):
        per_class_rows[name] = {
            "precision": float(per_class["precision"][index]),
            "recall": float(per_class["recall"][index]),
            "f1": float(per_class["f1"][index]),
            "specificity": float(per_class["specificity"][index]),
            "support": int(support[index]),
            "auc": per_class_auc[index],
        }
    result["per_class"] = per_class_rows
    return result


# --------------------------------------------------------------------------------------
# Comparison with paper Table 7
# --------------------------------------------------------------------------------------


def load_paper_benchmarks(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``configs/paper_benchmarks.json``."""
    return load_json(path or PAPER_BENCHMARKS_PATH)


def benchmark_rows(
    platform: str,
    val_metrics: dict[str, Any],
    full_metrics: dict[str, Any] | None,
    train_minutes: float,
    paper: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build comparison rows (percentages) against paper Table 7 for one platform."""
    paper_row = paper.get("table7", {}).get(platform)
    rows: list[dict[str, Any]] = []
    for paper_key, our_key in PAPER_METRIC_MAP:
        paper_value = paper_row[paper_key] if paper_row else None
        val_value = 100.0 * val_metrics[our_key]
        full_value = 100.0 * full_metrics[our_key] if full_metrics else None
        rows.append(
            {
                "metric": METRIC_LABELS[paper_key],
                "paper": paper_value,
                "val": val_value,
                "val_delta": None if paper_value is None else val_value - paper_value,
                "full": full_value,
                "full_delta": (
                    None if paper_value is None or full_value is None else full_value - paper_value
                ),
            }
        )
    paper_minutes = paper_row["training_minutes"] if paper_row else None
    rows.append(
        {
            "metric": "Training time (min)",
            "paper": paper_minutes,
            "val": train_minutes,
            "val_delta": None if paper_minutes is None else train_minutes - paper_minutes,
            "full": None,
            "full_delta": None,
        }
    )
    return rows


def _cell(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def format_benchmark_table(rows: list[dict[str, Any]], platform: str, num_classes: int) -> str:
    """Render the Table 7 comparison as a Markdown table."""
    lines = [
        f"### {platform} ({num_classes} classes): reproduction vs. paper Table 7 (MKA V3)",
        "",
        "| Metric | Paper | Ours: held-out 20% | Delta | Ours: full platform* | Delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {_cell(row['paper'])} | {_cell(row['val'])} | "
            f"{_cell(row['val_delta'], True)} | {_cell(row['full'])} | "
            f"{_cell(row['full_delta'], True)} |"
        )
    lines += [
        "",
        "*Full-platform scores include the training clips and are therefore optimistic; the "
        "paper's Table 7 values are consistent with evaluation on all clips of a platform. "
        "The held-out column is the honest generalization estimate. Precision, recall, F1 and "
        "specificity are support-weighted averages. Paper training times were measured on "
        "different hardware.",
    ]
    return "\n".join(lines)
