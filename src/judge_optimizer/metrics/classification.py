from __future__ import annotations

from collections import Counter
from typing import Any

import krippendorff
from sklearn.metrics import confusion_matrix

from judge_optimizer.metrics.quality import compute_relative_agreement


def _compute_nominal_krippendorff_alpha(
    labels_by_sample: list[list[str]],
    valid_labels: list[str],
) -> float:
    if not labels_by_sample:
        raise ValueError("labels_by_sample must not be empty.")

    samples_with_too_few_labels = [
        index
        for index, labels in enumerate(labels_by_sample)
        if len(labels) < 2
    ]
    if samples_with_too_few_labels:
        raise ValueError("Each sample must have at least two labels.")

    unknown_labels = sorted(
        {
            label
            for labels in labels_by_sample
            for label in labels
            if label not in valid_labels
        }
    )
    if unknown_labels:
        raise ValueError(
            "labels_by_sample contains labels outside valid_labels: "
            f"{', '.join(unknown_labels)}"
        )

    if all(len(set(labels)) == 1 for labels in labels_by_sample):
        return 1.0

    value_counts = [
        [labels.count(valid_label) for valid_label in valid_labels]
        for labels in labels_by_sample
    ]
    return float(
        krippendorff.alpha(
            value_counts=value_counts,
            value_domain=valid_labels,
            level_of_measurement="nominal",
        )
    )


def compute_classification_metrics(
    *,
    y_true: list[str],
    y_pred: list[str | None],
    valid_labels: list[str],
    assessor_labels: list[list[str]],
) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("y_true and y_pred must not be empty.")
    if not valid_labels:
        raise ValueError("valid_labels must not be empty.")
    if len(assessor_labels) != len(y_true):
        raise ValueError("assessor_labels and y_true must have the same length.")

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

    judge_assessor_agreement = _compute_nominal_krippendorff_alpha(
        [
            [gold_label, predicted_label]
            for gold_label, predicted_label in zip(y_true, filled_pred, strict=True)
        ],
        metric_labels,
    )
    assessor_agreement = _compute_nominal_krippendorff_alpha(
        assessor_labels,
        effective_labels,
    )
    invalid_count = sum(1 for label in filled_pred if label == invalid_label)
    cm = confusion_matrix(y_true, filled_pred, labels=metric_labels)

    return {
        "judge_assessor_agreement": judge_assessor_agreement,
        "assessor_agreement": assessor_agreement,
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
