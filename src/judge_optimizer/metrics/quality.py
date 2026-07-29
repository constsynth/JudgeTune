from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real


Score = Real | None


def _as_finite_float(value: Real, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def compute_relative_agreement(
    judge_assessor_agreement: Real,
    assessor_agreement: Real,
) -> float:
    """Compare judge agreement with the agreement achieved by human assessors.

    The result is intentionally not capped at one: a value above one means the
    judge agrees with assessors more strongly than assessors agree with each
    other under the same agreement measure.
    """

    judge_agreement = _as_finite_float(
        judge_assessor_agreement,
        name="judge_assessor_agreement",
    )
    human_agreement = _as_finite_float(
        assessor_agreement,
        name="assessor_agreement",
    )
    if human_agreement <= 0.0:
        raise ValueError("assessor_agreement must be greater than zero.")
    return judge_agreement / human_agreement


def compute_ranking_ability_score(
    better_scores: Sequence[Score],
    worse_scores: Sequence[Score],
    *,
    tie_credit: Real = 0.0,
) -> float:
    """Return pairwise accuracy for scores assigned to known better/worse items.

    Each position describes one comparison. A pair is correct when the known
    better item receives a strictly higher score. Missing or non-finite judge
    scores count as incorrect outputs. Ties receive ``tie_credit`` (zero by
    default), so callers can opt into half-credit without hiding the policy.
    """

    if len(better_scores) != len(worse_scores):
        raise ValueError("better_scores and worse_scores must have the same length.")
    if len(better_scores) == 0:
        raise ValueError("At least one ranking pair is required.")

    resolved_tie_credit = _as_finite_float(tie_credit, name="tie_credit")
    if not 0.0 <= resolved_tie_credit <= 1.0:
        raise ValueError("tie_credit must be between 0 and 1.")

    earned_credit = 0.0
    for better_score, worse_score in zip(better_scores, worse_scores, strict=True):
        if not _is_valid_score(better_score) or not _is_valid_score(worse_score):
            continue
        if float(better_score) > float(worse_score):
            earned_credit += 1.0
        elif float(better_score) == float(worse_score):
            earned_credit += resolved_tie_credit

    return earned_credit / len(better_scores)


def compute_pairwise_accuracy(
    better_scores: Sequence[Score],
    worse_scores: Sequence[Score],
    *,
    tie_credit: Real = 0.0,
) -> float:
    """Alias for :func:`compute_ranking_ability_score`."""

    return compute_ranking_ability_score(
        better_scores,
        worse_scores,
        tie_credit=tie_credit,
    )


def _is_valid_score(value: Score) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
