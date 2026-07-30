from __future__ import annotations

import statistics
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import optuna

from judge_optimizer.artifacts import (
    build_degradation_metadata,
    build_error_analysis,
    build_ranking_error_analysis,
    save_predictions,
    save_ranking_pair_predictions,
    write_json,
    write_jsonl,
)
from judge_optimizer.config import JudgeConfig, load_structured_file
from judge_optimizer.data import assessor_labels, gold_labels
from judge_optimizer.evaluation import run_judge, run_ranking_judge
from judge_optimizer.judges.langchain_openrouter import LangChainOpenRouterJudge
from judge_optimizer.metrics import (
    compute_classification_metrics,
    compute_objective_score,
    compute_ranking_ability_score,
)
from judge_optimizer.optimization.search_space import sample_generation_config
from judge_optimizer.types import (
    JudgeGenerationConfig,
    JudgeInput,
    JudgePrediction,
    RankingPairInput,
)


JudgeFactory = Callable[[JudgeGenerationConfig], Any]


def evaluate_generation_config(
    *,
    samples: list[JudgeInput] | list[RankingPairInput],
    judge_config: JudgeConfig,
    generation_config: JudgeGenerationConfig,
    experiment_dir: Path,
    trial_id: int,
    judge_factory: JudgeFactory | None = None,
) -> tuple[float, dict[str, Any]]:
    if judge_config.task.type == "ranking":
        if not all(isinstance(sample, RankingPairInput) for sample in samples):
            raise TypeError("ranking evaluation requires RankingPairInput samples.")
        return _evaluate_ranking_generation_config(
            pairs=samples,
            judge_config=judge_config,
            generation_config=generation_config,
            experiment_dir=experiment_dir,
            trial_id=trial_id,
            judge_factory=judge_factory,
        )
    if judge_config.task.type != "classification":
        raise ValueError(f"Unsupported task type: {judge_config.task.type!r}.")
    if not all(isinstance(sample, JudgeInput) for sample in samples):
        raise TypeError("classification evaluation requires JudgeInput samples.")

    if judge_factory is None:
        judge_factory = lambda config: LangChainOpenRouterJudge(
            generation_config=config,
            prompt_config=judge_config.prompt,
            valid_labels=set(judge_config.task.valid_labels),
            label_normalization=judge_config.task.label_normalization,
            require_label=True,
        )

    judge = judge_factory(generation_config)
    predictions: list[JudgePrediction] = run_judge(samples, judge)

    y_true = gold_labels(samples)
    y_pred = [prediction.label for prediction in predictions]
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        valid_labels=judge_config.task.valid_labels,
        assessor_labels=assessor_labels(samples),
    )
    parse_errors = sum(1 for prediction in predictions if prediction.parse_error)
    metrics["parse_error_rate"] = parse_errors / len(predictions) if predictions else 0.0
    latencies = [prediction.latency_seconds for prediction in predictions if prediction.latency_seconds is not None]
    metrics["latency_seconds_mean"] = statistics.fmean(latencies) if latencies else 0.0
    metrics["cost"] = 0.0

    objective_score = compute_objective_score(
        metrics=metrics,
        weights=judge_config.objective.weights,
        penalties=judge_config.objective.penalties,
    )

    trial_dir = experiment_dir / f"trial_{trial_id:04d}"
    predictions_path = trial_dir / "predictions.jsonl"
    error_analysis_path = trial_dir / "error_analysis.jsonl"
    metrics_path = trial_dir / "metrics.json"

    save_predictions(predictions_path, predictions)
    write_jsonl(
        error_analysis_path,
        build_error_analysis(
            samples=samples,
            predictions=predictions,
            generation_config=generation_config,
            prompt_id=judge_config.prompt.prompt_id,
        ),
    )
    write_json(
        metrics_path,
        {
            "objective_score": objective_score,
            "metrics": metrics,
            "generation_config": asdict(generation_config),
            "prompt_id": judge_config.prompt.prompt_id,
        },
    )

    return objective_score, {
        "objective_score": objective_score,
        "metrics": metrics,
        "generation_config": asdict(generation_config),
        "predictions_path": str(predictions_path),
        "error_analysis_path": str(error_analysis_path),
        "metrics_path": str(metrics_path),
    }


def _evaluate_ranking_generation_config(
    *,
    pairs: list[RankingPairInput],
    judge_config: JudgeConfig,
    generation_config: JudgeGenerationConfig,
    experiment_dir: Path,
    trial_id: int,
    judge_factory: JudgeFactory | None,
) -> tuple[float, dict[str, Any]]:
    if not pairs:
        raise ValueError("ranking evaluation requires at least one pair.")
    pair_ids = [pair.pair_id for pair in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("ranking evaluation requires unique pair IDs.")
    if judge_factory is None:
        judge_factory = lambda config: LangChainOpenRouterJudge(
            generation_config=config,
            prompt_config=judge_config.prompt,
            valid_labels=set(judge_config.task.valid_labels),
            label_normalization=judge_config.task.label_normalization,
            require_label=False,
            require_score=True,
            score_min=judge_config.task.score_min,
            score_max=judge_config.task.score_max,
        )

    judge = judge_factory(generation_config)
    predictions = run_ranking_judge(pairs, judge)
    valid_better_scores = [
        prediction.better_prediction.score
        if prediction.better_prediction.parse_error is None
        else None
        for prediction in predictions
    ]
    valid_worse_scores = [
        prediction.worse_prediction.score
        if prediction.worse_prediction.parse_error is None
        else None
        for prediction in predictions
    ]
    invalid_pairs = sum(
        better_score is None or worse_score is None
        for better_score, worse_score in zip(
            valid_better_scores,
            valid_worse_scores,
            strict=True,
        )
    )
    member_predictions = [
        member_prediction
        for pair_prediction in predictions
        for member_prediction in (
            pair_prediction.better_prediction,
            pair_prediction.worse_prediction,
        )
    ]
    parse_errors = sum(
        prediction.parse_error is not None for prediction in member_predictions
    )
    latencies = [
        prediction.latency_seconds
        for prediction in member_predictions
        if prediction.latency_seconds is not None
    ]
    metrics: dict[str, float] = {
        "ranking_ability_score": compute_ranking_ability_score(
            valid_better_scores,
            valid_worse_scores,
        ),
        "invalid_output_rate": invalid_pairs / len(pairs),
        "parse_error_rate": parse_errors / len(member_predictions),
        "latency_seconds_mean": statistics.fmean(latencies) if latencies else 0.0,
        "cost": 0.0,
        "pair_count": float(len(pairs)),
        "valid_pair_count": float(len(pairs) - invalid_pairs),
    }
    objective_score = compute_objective_score(
        metrics=metrics,
        weights=judge_config.objective.weights,
        penalties=judge_config.objective.penalties,
    )

    trial_dir = experiment_dir / f"trial_{trial_id:04d}"
    predictions_path = trial_dir / "pair_predictions.jsonl"
    degradation_metadata_path = trial_dir / "degradation_metadata.jsonl"
    error_analysis_path = trial_dir / "error_analysis.jsonl"
    metrics_path = trial_dir / "metrics.json"
    save_ranking_pair_predictions(predictions_path, predictions)
    write_jsonl(
        degradation_metadata_path,
        build_degradation_metadata(pairs),
    )
    write_jsonl(
        error_analysis_path,
        build_ranking_error_analysis(
            pairs=pairs,
            predictions=predictions,
            generation_config=generation_config,
            prompt_id=judge_config.prompt.prompt_id,
        ),
    )
    write_json(
        metrics_path,
        {
            "objective_score": objective_score,
            "metrics": metrics,
            "generation_config": asdict(generation_config),
            "prompt_id": judge_config.prompt.prompt_id,
        },
    )

    return objective_score, {
        "objective_score": objective_score,
        "metrics": metrics,
        "generation_config": asdict(generation_config),
        "predictions_path": str(predictions_path),
        "pair_predictions_path": str(predictions_path),
        "degradation_metadata_path": str(degradation_metadata_path),
        "error_analysis_path": str(error_analysis_path),
        "metrics_path": str(metrics_path),
    }


def run_optuna_optimization(
    *,
    samples: list[JudgeInput] | list[RankingPairInput],
    judge_config: JudgeConfig,
    search_space_path: str | Path,
    n_trials: int,
    output_dir: str | Path = "experiments/optuna",
    study_name: str | None = None,
    judge_factory: JudgeFactory | None = None,
) -> dict[str, Any]:
    search_space = load_structured_file(search_space_path)
    experiment_id = study_name or f"{judge_config.name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    experiment_dir = Path(output_dir) / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=judge_config.seed)
    study = optuna.create_study(direction="maximize", study_name=experiment_id, sampler=sampler)
    trial_artifacts: dict[int, dict[str, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        generation_config = sample_generation_config(
            trial=trial,
            provider=judge_config.generation.provider,
            search_space=search_space,
            default_max_tokens=judge_config.generation.max_tokens,
        )
        score, artifacts = evaluate_generation_config(
            samples=samples,
            judge_config=judge_config,
            generation_config=generation_config,
            experiment_dir=experiment_dir,
            trial_id=trial.number,
            judge_factory=judge_factory,
        )
        trial_artifacts[trial.number] = artifacts
        for name, value in artifacts["metrics"].items():
            if isinstance(value, int | float):
                trial.set_user_attr(name, float(value))
        trial.set_user_attr("predictions_path", artifacts["predictions_path"])
        trial.set_user_attr("error_analysis_path", artifacts["error_analysis_path"])
        if "degradation_metadata_path" in artifacts:
            trial.set_user_attr(
                "degradation_metadata_path",
                artifacts["degradation_metadata_path"],
            )
        return score

    study.optimize(objective, n_trials=n_trials)

    best_artifacts = trial_artifacts[study.best_trial.number]
    summary = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "judge_name": judge_config.name,
        "prompt_id": judge_config.prompt.prompt_id,
        "objective_formula": {
            "name": judge_config.objective.name,
            "weights": judge_config.objective.weights,
            "penalties": judge_config.objective.penalties,
        },
        "seed": judge_config.seed,
        "cache_enabled": judge_config.cache_enabled,
        "best_trial": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_artifacts": best_artifacts,
        "trials": [
            {
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "user_attrs": trial.user_attrs,
            }
            for trial in study.trials
        ],
    }
    write_json(experiment_dir / "summary.json", summary)
    write_json(experiment_dir / "best_config.json", best_artifacts)
    return summary
