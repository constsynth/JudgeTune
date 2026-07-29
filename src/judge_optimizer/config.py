from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from judge_optimizer.types import JudgeGenerationConfig, JudgePromptConfig


@dataclass(frozen=True)
class ObjectiveConfig:
    name: str
    weights: dict[str, float]
    penalties: dict[str, float]


@dataclass(frozen=True)
class TaskConfig:
    type: str
    valid_labels: list[str]
    label_normalization: dict[str, str]
    assessor_agreement: float


@dataclass(frozen=True)
class JudgeConfig:
    name: str
    task: TaskConfig
    generation: JudgeGenerationConfig
    prompt: JudgePromptConfig
    metrics: list[str]
    objective: ObjectiveConfig
    seed: int
    cache_enabled: bool


def load_structured_file(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def load_prompt(prompt_path: str | Path, base_dir: Path | None = None) -> str:
    path = Path(prompt_path)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.read_text(encoding="utf-8")


def load_judge_config(path: str | Path) -> JudgeConfig:
    path = Path(path)
    raw = load_structured_file(path)
    judge = raw["judge"]
    repo_root = path.parent.parent.parent if path.parts[-3:-1] == ("configs", "judge") else Path.cwd()

    prompt_raw = judge["prompt"]
    system_prompt_path = prompt_raw["system_prompt_path"]
    prompt = JudgePromptConfig(
        prompt_id=prompt_raw["prompt_id"],
        system_prompt=load_prompt(system_prompt_path, repo_root),
        few_shot_ids=list(prompt_raw.get("few_shot_ids", [])),
        output_schema=prompt_raw["output_schema"],
    )

    generation_raw = judge["generation"]
    generation = JudgeGenerationConfig(
        provider=generation_raw["provider"],
        model=generation_raw["model"],
        temperature=float(generation_raw.get("temperature", 0.0)),
        top_p=generation_raw.get("top_p"),
        top_k=generation_raw.get("top_k"),
        max_tokens=generation_raw.get("max_tokens"),
    )

    task_raw = judge["task"]
    task = TaskConfig(
        type=task_raw["type"],
        valid_labels=list(task_raw["valid_labels"]),
        label_normalization=dict(task_raw.get("label_normalization", {})),
        assessor_agreement=float(task_raw.get("assessor_agreement", 1.0)),
    )

    objective_raw = judge["objective"]
    objective = ObjectiveConfig(
        name=objective_raw["name"],
        weights=dict(objective_raw["weights"]),
        penalties=dict(judge.get("penalties", {})),
    )

    return JudgeConfig(
        name=judge["name"],
        task=task,
        generation=generation,
        prompt=prompt,
        metrics=list(judge["metrics"]["include"]),
        objective=objective,
        seed=int(judge.get("seed", 13)),
        cache_enabled=bool(judge.get("cache", {}).get("enabled", False)),
    )
