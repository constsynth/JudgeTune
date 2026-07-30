from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class JudgeInput:
    sample_id: str
    task_description: str
    evaluation_criteria: str
    candidate_output: str
    gold_label: str | None = None
    reference_output: str | None = None
    context: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    split: str | None = None
    assessor_labels: list[str] | None = None


@dataclass(frozen=True)
class JudgePrediction:
    sample_id: str
    label: str | None
    score: float | None
    reasoning: str | None
    confidence: float | None
    raw_response: str
    parse_error: str | None = None
    parsed_output: dict[str, Any] | None = None
    latency_seconds: float | None = None


@dataclass(frozen=True)
class DegradationMetadata:
    heuristic: str
    source_sample_id: str
    seed: int
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankingPairInput:
    pair_id: str
    source_sample_id: str
    task_description: str
    evaluation_criteria: str
    better_output: str
    worse_output: str
    reference_output: str | None = None
    context: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    degradation: DegradationMetadata | None = None
    split: str | None = None


@dataclass(frozen=True)
class RankingPairPrediction:
    pair_id: str
    source_sample_id: str
    better_prediction: JudgePrediction
    worse_prediction: JudgePrediction
    degradation: DegradationMetadata | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeGenerationConfig:
    provider: str
    model: str
    temperature: float
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None

    def provider_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs


@dataclass(frozen=True)
class JudgePromptConfig:
    prompt_id: str
    system_prompt: str
    few_shot_ids: list[str]
    output_schema: str


@dataclass(frozen=True)
class JudgeExperimentResult:
    experiment_id: str
    generation_config: JudgeGenerationConfig
    prompt_config: JudgePromptConfig
    metrics: dict[str, float]
    objective_score: float
    predictions_path: str
    error_analysis_path: str


def to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value
