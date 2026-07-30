from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from judge_optimizer.types import JudgeGenerationConfig, JudgeInput, JudgePrediction


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def save_predictions(path: str | Path, predictions: list[JudgePrediction]) -> None:
    write_jsonl(path, [asdict(prediction) for prediction in predictions])


def build_error_analysis(
    *,
    samples: list[JudgeInput],
    predictions: list[JudgePrediction],
    generation_config: JudgeGenerationConfig,
    prompt_id: str,
) -> list[dict[str, Any]]:
    by_id = {prediction.sample_id: prediction for prediction in predictions}
    rows: list[dict[str, Any]] = []
    for sample in samples:
        prediction = by_id[sample.sample_id]
        if prediction.parse_error:
            error_type = "parse_error" if prediction.label is None else "invalid_output"
        elif prediction.label != sample.gold_label:
            error_type = "wrong_class"
        else:
            error_type = "correct"
        rows.append(
            {
                "sample_id": sample.sample_id,
                "gold_label": sample.gold_label,
                "assessor_labels": sample.assessor_labels,
                "predicted_label": prediction.label,
                "raw_llm_response": prediction.raw_response,
                "parsed_output": prediction.parsed_output,
                "reasoning": prediction.reasoning,
                "prompt_id": prompt_id,
                "generation_config": asdict(generation_config),
                "parse_status": "error" if prediction.parse_error else "ok",
                "parse_error": prediction.parse_error,
                "error_type": error_type,
            }
        )
    return rows
