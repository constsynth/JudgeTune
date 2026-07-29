import pytest

from judge_optimizer.metrics import (
    compute_classification_metrics,
    compute_objective_score,
    compute_pairwise_accuracy,
    compute_ranking_ability_score,
    compute_relative_agreement,
)


def test_classification_metrics_report_relative_agreement_and_invalid_outputs() -> None:
    metrics = compute_classification_metrics(
        y_true=["correct", "incorrect", "correct"],
        y_pred=["correct", None, "incorrect"],
        valid_labels=["correct", "incorrect"],
        assessor_agreement=0.8,
    )

    assert metrics["invalid_output_rate"] == 1 / 3
    assert "__invalid__" in metrics["prediction_distribution"]
    assert metrics["relative_agreement"] == pytest.approx(
        metrics["judge_assessor_agreement"] / 0.8
    )
    assert "accuracy" not in metrics
    assert "precision_macro" not in metrics
    assert "f1_micro" not in metrics


def test_relative_agreement_uses_human_agreement_as_baseline() -> None:
    assert compute_relative_agreement(0.6, 0.75) == pytest.approx(0.8)
    assert compute_relative_agreement(0.9, 0.75) == pytest.approx(1.2)


def test_relative_agreement_rejects_zero_baseline() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        compute_relative_agreement(0.5, 0.0)


def test_ranking_ability_counts_invalid_scores_and_ties_as_incorrect() -> None:
    score = compute_ranking_ability_score(
        better_scores=[0.9, 0.2, None, 0.7],
        worse_scores=[0.1, 0.3, 0.4, 0.7],
    )

    assert score == 0.25
    assert compute_pairwise_accuracy(
        [0.9, 0.2, None, 0.7],
        [0.1, 0.3, 0.4, 0.7],
        tie_credit=0.5,
    ) == 0.375


def test_single_class_perfect_agreement_is_one() -> None:
    metrics = compute_classification_metrics(
        y_true=["correct", "correct"],
        y_pred=["correct", "correct"],
        valid_labels=["correct", "incorrect"],
    )

    assert metrics["relative_agreement"] == 1.0


def test_objective_applies_penalties() -> None:
    score = compute_objective_score(
        metrics={"relative_agreement": 0.5, "invalid_output_rate": 0.2},
        weights={"relative_agreement": 1.0},
        penalties={"invalid_output_penalty": 0.5},
    )

    assert score == 0.4
