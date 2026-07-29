from __future__ import annotations

import math
from collections import Counter
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix

from judge_optimizer.metrics.quality import compute_relative_agreement


def _safe_float(value: float) -> float:
    if value is None or math.isnan(value) or math.isinf(value):
        return 0.0
    return float(value)


def compute_classification_metrics(
    *,
    y_true: list[str],
    y_pred: list[str | None],
    valid_labels: list[str],
    assessor_agreement: float = 1.0,
) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("y_true and y_pred must not be empty.")
    if not valid_labels:
        raise ValueError("valid_labels must not be empty.")

    unknown_gold_labels = sorted(set(y_true) - set(valid_labels))
    if unknown_gold_labels:
        raise ValueError(
            "y_true contains labels outside valid_labels: "
            f"{', '.join(unknown_gold_labels)}"
        )

    invalid_label = "__invalid__"
    effective_labels = list(valid_labels)
    filled_pred = [label if label in valid_labels else invalid_label for label in y_pred]
    metric_labels = effective_labels + [invalid_label]

    if y_true == filled_pred:
        judge_assessor_agreement = 1.0
    else:
        judge_assessor_agreement = _safe_float(
            float(cohen_kappa_score(y_true, filled_pred, labels=metric_labels))
        )
    invalid_count = sum(1 for label in filled_pred if label == invalid_label)
    cm = confusion_matrix(y_true, filled_pred, labels=metric_labels)

    return {
        "judge_assessor_agreement": judge_assessor_agreement,
        "assessor_agreement": float(assessor_agreement),
        "relative_agreement": compute_relative_agreement(
            judge_assessor_agreement=judge_assessor_agreement,
            assessor_agreement=assessor_agreement,
        ),
        "invalid_output_rate": invalid_count / len(y_true),
        "gold_distribution": dict(Counter(y_true)),
        "prediction_distribution": dict(Counter(filled_pred)),
        "confusion_matrix": {
            "labels": metric_labels,
            "matrix": cm.astype(int).tolist(),
        },
    }
