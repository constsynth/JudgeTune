from __future__ import annotations

from collections.abc import Sequence


def compute_relative_agreement(
    judge_assessor_agreement: float,
    assessor_agreement: float,
) -> float:
    """Compare judge agreement with the agreement achieved by human assessors.

    The result is intentionally not capped at one: a value above one means the
    judge agrees with assessors more strongly than assessors agree with each
    other under the same agreement measure.
    """

    if assessor_agreement <= 0.0:
        raise ValueError("assessor_agreement must be greater than zero.")
    return judge_assessor_agreement / assessor_agreement


def compute_ranking_ability_score(
    better_scores: Sequence[float | None],
    worse_scores: Sequence[float | None],
) -> float:
    """Return the share of known better items that receive a higher score.

    Each position describes one comparison. A pair is correct when both scores
    are valid and the known better item receives a strictly higher score.
    Missing scores remain in the denominator so failed pairs are not discarded.
    """

    if len(better_scores) != len(worse_scores):
        raise ValueError("better_scores and worse_scores must have the same length.")
    if len(better_scores) == 0:
        raise ValueError("At least one ranking pair is required.")

    correctly_ranked = sum(
        better_score is not None
        and worse_score is not None
        and better_score > worse_score
        for better_score, worse_score in zip(
            better_scores,
            worse_scores,
            strict=True,
        )
    )
    return correctly_ranked / len(better_scores)
