from __future__ import annotations

from typing import Any

import optuna

from judge_optimizer.types import JudgeGenerationConfig


def sample_generation_config(
    *,
    trial: optuna.Trial,
    provider: str,
    search_space: dict[str, Any],
    default_max_tokens: int | None,
) -> JudgeGenerationConfig:
    values: dict[str, Any] = {}
    for name, spec in search_space["generation_search_space"].items():
        kind = spec["type"]
        if kind == "categorical":
            values[name] = trial.suggest_categorical(name, spec["values"])
        elif kind == "float":
            values[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]))
        elif kind == "int":
            values[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        else:
            raise ValueError(f"Unsupported search-space type {kind!r} for {name!r}.")

    return JudgeGenerationConfig(
        provider=provider,
        model=values["model"],
        temperature=float(values.get("temperature", 0.0)),
        top_p=values.get("top_p"),
        top_k=values.get("top_k"),
        max_tokens=values.get("max_tokens", default_max_tokens),
    )
