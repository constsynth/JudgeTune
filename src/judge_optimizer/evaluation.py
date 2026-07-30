from __future__ import annotations

import time
from dataclasses import asdict

from judge_optimizer.types import (
    JudgeInput,
    JudgePrediction,
    RankingPairInput,
    RankingPairPrediction,
)


def run_judge(samples: list[JudgeInput], judge) -> list[JudgePrediction]:
    predictions: list[JudgePrediction] = []
    for sample in samples:
        started = time.perf_counter()
        prediction = judge.predict(sample)
        if prediction.latency_seconds is None:
            prediction = JudgePrediction(
                sample_id=prediction.sample_id,
                label=prediction.label,
                score=prediction.score,
                reasoning=prediction.reasoning,
                confidence=prediction.confidence,
                raw_response=prediction.raw_response,
                parse_error=prediction.parse_error,
                parsed_output=prediction.parsed_output,
                latency_seconds=time.perf_counter() - started,
            )
        predictions.append(prediction)
    return predictions


def _pair_member_input(
    pair: RankingPairInput,
    *,
    member: str,
    candidate_output: str,
) -> JudgeInput:
    metadata = {
        **pair.metadata,
        "pair_id": pair.pair_id,
        "pair_member": member,
        "source_sample_id": pair.source_sample_id,
    }
    if pair.degradation is not None:
        metadata["degradation"] = asdict(pair.degradation)
    return JudgeInput(
        sample_id=f"{pair.pair_id}:{member}",
        task_description=pair.task_description,
        evaluation_criteria=pair.evaluation_criteria,
        candidate_output=candidate_output,
        reference_output=pair.reference_output,
        context=pair.context,
        metadata=metadata,
        split=pair.split,
    )


def run_ranking_judge(
    pairs: list[RankingPairInput],
    judge,
) -> list[RankingPairPrediction]:
    pair_predictions: list[RankingPairPrediction] = []
    for pair in pairs:
        better_input = _pair_member_input(
            pair,
            member="better",
            candidate_output=pair.better_output,
        )
        worse_input = _pair_member_input(
            pair,
            member="worse",
            candidate_output=pair.worse_output,
        )
        better_prediction, worse_prediction = run_judge(
            [better_input, worse_input],
            judge,
        )
        pair_predictions.append(
            RankingPairPrediction(
                pair_id=pair.pair_id,
                source_sample_id=pair.source_sample_id,
                better_prediction=better_prediction,
                worse_prediction=worse_prediction,
                degradation=pair.degradation,
                metadata=pair.metadata,
            )
        )
    return pair_predictions
