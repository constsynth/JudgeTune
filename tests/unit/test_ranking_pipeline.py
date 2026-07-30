from __future__ import annotations

import json
from pathlib import Path

import pytest

from judge_optimizer.augmentation import generate_degraded_pairs
from judge_optimizer.config import load_judge_config
from judge_optimizer.data import load_jsonl_dataset, load_ranking_pairs
from judge_optimizer.optimization import run_optuna_optimization
from judge_optimizer.optimization.optuna_optimizer import evaluate_generation_config
from judge_optimizer.parsing import parse_judge_response
from judge_optimizer.types import (
    DegradationMetadata,
    JudgeInput,
    JudgePrediction,
    RankingPairInput,
)


class PairScoreJudge:
    def __init__(self, scores: dict[tuple[str, str], float | None]) -> None:
        self._scores = scores

    def predict(self, sample: JudgeInput) -> JudgePrediction:
        pair_id = str(sample.metadata["pair_id"])
        member = str(sample.metadata["pair_member"])
        score = self._scores[(pair_id, member)]
        parse_error = "missing_score" if score is None else None
        raw_response = "{}" if score is None else json.dumps({"score": score})
        return JudgePrediction(
            sample_id=sample.sample_id,
            label=None,
            score=score,
            reasoning="fake",
            confidence=1.0,
            raw_response=raw_response,
            parse_error=parse_error,
            parsed_output={} if score is None else {"score": score},
            latency_seconds=0.01,
        )


def _pair(pair_id: str) -> RankingPairInput:
    source_sample_id = f"source_{pair_id}"
    return RankingPairInput(
        pair_id=pair_id,
        source_sample_id=source_sample_id,
        task_description="Explain the result.",
        evaluation_criteria="The answer must include the result and explanation.",
        better_output="The result is four because two plus two equals four.",
        worse_output="The result is four.",
        metadata={"fixture": True},
        degradation=DegradationMetadata(
            heuristic="truncate_tail",
            source_sample_id=source_sample_id,
            seed=13,
            config={"retain_fraction": 0.5},
        ),
        split="dev",
    )


def test_load_ranking_pairs_preserves_pair_and_degradation_metadata() -> None:
    pairs = load_ranking_pairs("data/fixtures/ranking_fixture.jsonl", split="dev")

    assert [pair.pair_id for pair in pairs] == ["rank_dev_001", "rank_dev_002"]
    assert pairs[0].better_output != pairs[0].worse_output
    assert pairs[0].degradation is not None
    assert pairs[0].degradation.source_sample_id == pairs[0].source_sample_id
    assert pairs[0].degradation.config == {"retain_fraction": 0.5}


def test_load_ranking_pairs_rejects_identical_outputs(tmp_path: Path) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        json.dumps(
            {
                "pair_id": "pair_1",
                "source_sample_id": "source_1",
                "split": "dev",
                "task_description": "Task",
                "evaluation_criteria": "Criteria",
                "better_output": "same",
                "worse_output": "same",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must differ"):
        load_ranking_pairs(path)


def test_truncate_tail_degradation_is_deterministic_and_preserves_source_fields() -> None:
    sample = load_jsonl_dataset(
        "data/fixtures/classification_fixture.jsonl",
        split="dev",
    )[2]

    first = generate_degraded_pairs(
        [sample],
        heuristic="truncate_tail",
        seed=31,
        config={"retain_fraction": 0.5},
    )[0]
    second = generate_degraded_pairs(
        [sample],
        heuristic="truncate_tail",
        seed=31,
        config={"retain_fraction": 0.5},
    )[0]

    assert first == second
    assert first.better_output == sample.candidate_output
    assert first.worse_output != sample.candidate_output
    assert first.task_description == sample.task_description
    assert first.evaluation_criteria == sample.evaluation_criteria
    assert first.metadata == sample.metadata
    assert first.degradation is not None
    assert first.degradation.seed == 31
    assert first.degradation.heuristic == "truncate_tail"


@pytest.mark.parametrize(
    ("raw_response", "expected_score", "expected_error"),
    [
        ('{"score": 3, "reasoning": "good"}', 3.0, None),
        ('{"reasoning": "missing"}', None, "missing_score"),
        ('{"score": "high"}', None, "invalid_score"),
        ('{"score": "NaN"}', None, "invalid_score"),
        ('{"score": 5}', None, "score_out_of_range"),
    ],
)
def test_ranking_score_parsing_is_strict(
    raw_response: str,
    expected_score: float | None,
    expected_error: str | None,
) -> None:
    prediction = parse_judge_response(
        sample_id="pair_1:better",
        raw_response=raw_response,
        valid_labels=set(),
        require_label=False,
        require_score=True,
        score_min=0,
        score_max=4,
    )

    assert prediction.score == expected_score
    assert prediction.parse_error == expected_error


def test_ranking_evaluation_keeps_invalid_pairs_and_serializes_audit_artifacts(
    tmp_path: Path,
) -> None:
    pairs = [_pair("correct"), _pair("incorrect"), _pair("invalid")]
    scores = {
        ("correct", "better"): 4.0,
        ("correct", "worse"): 1.0,
        ("incorrect", "better"): 1.0,
        ("incorrect", "worse"): 3.0,
        ("invalid", "better"): None,
        ("invalid", "worse"): 1.0,
    }
    config = load_judge_config("configs/judge/ranking_judge_v1.yaml")

    objective_score, artifacts = evaluate_generation_config(
        samples=pairs,
        judge_config=config,
        generation_config=config.generation,
        experiment_dir=tmp_path,
        trial_id=0,
        judge_factory=lambda generation_config: PairScoreJudge(scores),
    )

    assert artifacts["metrics"]["ranking_ability_score"] == pytest.approx(1 / 3)
    assert artifacts["metrics"]["invalid_output_rate"] == pytest.approx(1 / 3)
    assert objective_score < 1 / 3

    prediction_rows = [
        json.loads(line)
        for line in Path(artifacts["pair_predictions_path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    error_rows = [
        json.loads(line)
        for line in Path(artifacts["error_analysis_path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    degradation_rows = [
        json.loads(line)
        for line in Path(artifacts["degradation_metadata_path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["pair_id"] for row in prediction_rows] == [
        "correct",
        "incorrect",
        "invalid",
    ]
    assert [row["error_type"] for row in error_rows] == [
        "correct",
        "incorrect_order",
        "parse_error",
    ]
    assert degradation_rows[0]["degradation"]["seed"] == 13
    assert Path(artifacts["metrics_path"]).exists()


def test_optuna_uses_ranking_ability_as_configured_objective(tmp_path: Path) -> None:
    config = load_judge_config("configs/judge/ranking_judge_v1.yaml")
    pairs = load_ranking_pairs("data/fixtures/ranking_fixture.jsonl", split="dev")
    scores = {
        (pair.pair_id, member): 4.0 if member == "better" else 1.0
        for pair in pairs
        for member in ("better", "worse")
    }

    summary = run_optuna_optimization(
        samples=pairs,
        judge_config=config,
        search_space_path="configs/optuna/generation_search_space.yaml",
        n_trials=1,
        output_dir=tmp_path,
        judge_factory=lambda generation_config: PairScoreJudge(scores),
    )

    assert summary["objective_formula"]["name"] == "ranking_ability_score"
    assert summary["best_value"] == 1.0
    assert summary["best_artifacts"]["metrics"]["ranking_ability_score"] == 1.0
