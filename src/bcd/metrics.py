"""Classification metrics, with an emphasis on clinically meaningful ones."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, classes: list[str],
                    positive_class: str | None = "malignant") -> dict:
    """Compute overall metrics plus cancer-vs-rest sensitivity / specificity / AUC.

    In screening, a missed cancer (false negative) is far costlier than a false alarm,
    so sensitivity on the positive class is reported alongside accuracy.
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(1)
    n = len(classes)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n))).tolist(),
    }
    try:
        if n == 2:
            out["auc"] = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            out["auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                             labels=list(range(n))))
    except ValueError:  # only one class present in y_true
        out["auc"] = float("nan")

    if positive_class in classes:
        p = classes.index(positive_class)
        t = (y_true == p).astype(int)
        pr = (y_pred == p).astype(int)
        tp = int(((t == 1) & (pr == 1)).sum())
        tn = int(((t == 0) & (pr == 0)).sum())
        fp = int(((t == 0) & (pr == 1)).sum())
        fn = int(((t == 1) & (pr == 0)).sum())
        out["sensitivity"] = tp / (tp + fn) if (tp + fn) else float("nan")
        out["specificity"] = tn / (tn + fp) if (tn + fp) else float("nan")
        out["ppv"] = tp / (tp + fp) if (tp + fp) else float("nan")
        try:
            out[f"auc_{positive_class}_vs_rest"] = float(roc_auc_score(t, probs[:, p]))
        except ValueError:
            out[f"auc_{positive_class}_vs_rest"] = float("nan")
    return out
