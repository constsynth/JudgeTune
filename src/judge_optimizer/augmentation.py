from __future__ import annotations

from collections.abc import Mapping

from judge_optimizer.types import DegradationMetadata, JudgeInput, RankingPairInput


def _truncate_tail(text: str, config: Mapping[str, object]) -> str:
    retain_fraction = config.get("retain_fraction", 0.5)
    if isinstance(retain_fraction, bool) or not isinstance(retain_fraction, int | float):
        raise ValueError("truncate_tail retain_fraction must be numeric.")
    if not 0.0 < float(retain_fraction) < 1.0:
        raise ValueError("truncate_tail retain_fraction must be between zero and one.")

    words = text.split()
    if len(words) < 2:
        raise ValueError("truncate_tail requires a candidate output with at least two words.")
    retained_count = max(1, int(len(words) * float(retain_fraction)))
    return " ".join(words[:retained_count])


def generate_degraded_pairs(
    samples: list[JudgeInput],
    *,
    heuristic: str,
    seed: int,
    config: Mapping[str, object] | None = None,
) -> list[RankingPairInput]:
    """Create reproducible ranking pairs without mutating source samples."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    degradation_config = dict(config or {})
    if heuristic != "truncate_tail":
        raise ValueError(f"Unsupported degradation heuristic: {heuristic!r}.")

    pairs: list[RankingPairInput] = []
    for sample in samples:
        worse_output = _truncate_tail(sample.candidate_output, degradation_config)
        pairs.append(
            RankingPairInput(
                pair_id=f"{sample.sample_id}:{heuristic}:{seed}",
                source_sample_id=sample.sample_id,
                task_description=sample.task_description,
                evaluation_criteria=sample.evaluation_criteria,
                better_output=sample.candidate_output,
                worse_output=worse_output,
                reference_output=sample.reference_output,
                context=sample.context,
                metadata=dict(sample.metadata),
                degradation=DegradationMetadata(
                    heuristic=heuristic,
                    source_sample_id=sample.sample_id,
                    seed=seed,
                    config=degradation_config,
                ),
                split=sample.split,
            )
        )
    return pairs
