"""Classification metrics in the paper's format, plus a JSON-friendly report."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .data import CLASS_NAMES


def report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy plus macro precision / recall / F1, per-class F1 and the confusion matrix (%)."""
    return {
        "n": int(len(y_true)),
        "accuracy": round(100 * accuracy_score(y_true, y_pred), 2),
        "precision_macro": round(100 * precision_score(y_true, y_pred, average="macro", zero_division=0), 2),
        "recall_macro": round(100 * recall_score(y_true, y_pred, average="macro", zero_division=0), 2),
        "f1_macro": round(100 * f1_score(y_true, y_pred, average="macro", zero_division=0), 2),
        "f1_per_class": {c: round(100 * f, 2) for c, f in zip(
            CLASS_NAMES, f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0))},
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "class_share": {c: round(100 * float(np.mean(y_true == i)), 2) for i, c in enumerate(CLASS_NAMES)},
    }
