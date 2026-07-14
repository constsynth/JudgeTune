from __future__ import annotations

import time

from judge_optimizer.types import JudgeInput, JudgePrediction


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
