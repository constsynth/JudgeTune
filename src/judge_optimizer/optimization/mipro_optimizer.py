from __future__ import annotations

from pathlib import Path
from typing import Any

from judge_optimizer.artifacts import write_json


def run_mipro_placeholder(*, output_dir: str | Path = "experiments/mipro") -> dict[str, Any]:
    """Create an explicit placeholder artifact for prompt optimization.

    The MVP keeps MIPROv2 separate from Optuna. A full implementation can replace this
    function with a `dspy.MIPROv2` program without changing the Optuna workflow.
    """

    artifact = {
        "status": "not_run",
        "optimizer": "dspy.MIPROv2",
        "reason": "MVP exposes the pipeline slot but does not optimize prompts automatically.",
    }
    path = Path(output_dir) / "mipro_placeholder.json"
    write_json(path, artifact)
    artifact["path"] = str(path)
    return artifact
