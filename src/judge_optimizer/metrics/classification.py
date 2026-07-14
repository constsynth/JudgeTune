from __future__ import annotations

import math
from collections import Counter
from typing import Any

import krippendorff
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def _safe_float(value: float) -> float:
    if value is None or math.isnan(value) or math.isinf(value):
        return 0.0
    return float(value)


def _krippendorff_alpha(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    label_to_code = {label: idx for idx, label in enumerate(labels)}
    try:
        reliability = np.array(
            [
                [label_to_code[label] for label in y_true],
                [label_to_code[label] for label in y_pred],
            ],
            dtype=float,
        )
        return _safe_float(float(krippendorff.alpha(reliability_data=reliability, level_of_measurement="nominal")))
    except Exception:
        return 0.0


def compute_classification_metrics(
    *,
    y_true: list[str],
    y_pred: list[str | None],
    valid_labels: list[str],
) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    invalid_label = "__invalid__"
    effective_labels = list(valid_labels)
    filled_pred = [label if label in valid_labels else invalid_label for label in y_pred]
    metric_labels = effective_labels + [invalid_label]

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        filled_pred,
        labels=effective_labels,
        average="macro",
        zero_division=0,
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true,
        filled_pred,
        labels=effective_labels,
        average="micro",
        zero_division=0,
    )
    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        y_true,
        filled_pred,
        labels=effective_labels,
        average=None,
        zero_division=0,
    )

    valid_pairs = [(gold, pred) for gold, pred in zip(y_true, filled_pred, strict=True) if pred != invalid_label]
    if valid_pairs:
        kappa = _safe_float(float(cohen_kappa_score([p[0] for p in valid_pairs], [p[1] for p in valid_pairs], labels=effective_labels)))
        alpha = _krippendorff_alpha([p[0] for p in valid_pairs], [p[1] for p in valid_pairs], effective_labels)
    else:
        kappa = 0.0
        alpha = 0.0

    invalid_count = sum(1 for label in filled_pred if label == invalid_label)
    cm = confusion_matrix(y_true, filled_pred, labels=metric_labels)

    return {
        "cohen_kappa": kappa,
        "krippendorff_alpha": alpha,
        "accuracy": _safe_float(float(accuracy_score(y_true, filled_pred))),
        "precision_macro": _safe_float(float(precision_macro)),
        "recall_macro": _safe_float(float(recall_macro)),
        "f1_macro": _safe_float(float(f1_macro)),
        "precision_micro": _safe_float(float(precision_micro)),
        "recall_micro": _safe_float(float(recall_micro)),
        "f1_micro": _safe_float(float(f1_micro)),
        "invalid_output_rate": invalid_count / len(y_true) if y_true else 0.0,
        "gold_distribution": dict(Counter(y_true)),
        "prediction_distribution": dict(Counter(filled_pred)),
        "per_class": {
            label: {
                "precision": _safe_float(float(per_precision[idx])),
                "recall": _safe_float(float(per_recall[idx])),
                "f1": _safe_float(float(per_f1[idx])),
                "support": int(per_support[idx]),
            }
            for idx, label in enumerate(effective_labels)
        },
        "confusion_matrix": {
            "labels": metric_labels,
            "matrix": cm.astype(int).tolist(),
        },
    }
