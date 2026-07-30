from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge_optimizer.config import load_judge_config
from judge_optimizer.data import load_evaluation_dataset
from judge_optimizer.optimization.optuna_optimizer import evaluate_generation_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one final evaluation on a selected split.")
    parser.add_argument("--judge-config", default="configs/judge/general_judge_v1.yaml")
    parser.add_argument("--dataset", default="data/fixtures/classification_fixture.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default="experiments/final")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    judge_config = load_judge_config(args.judge_config)
    generation_config = judge_config.generation
    generation_overrides = {}
    if args.model is not None:
        generation_overrides["model"] = args.model
    if args.temperature is not None:
        generation_overrides["temperature"] = args.temperature
    if args.top_p is not None:
        generation_overrides["top_p"] = args.top_p
    if args.top_k is not None:
        generation_overrides["top_k"] = args.top_k
    if generation_overrides:
        generation_config = replace(generation_config, **generation_overrides)

    samples = load_evaluation_dataset(
        args.dataset,
        task_type=judge_config.task.type,
        split=args.split,
    )
    score, artifacts = evaluate_generation_config(
        samples=samples,
        judge_config=judge_config,
        generation_config=generation_config,
        experiment_dir=Path(args.output_dir) / judge_config.name,
        trial_id=0,
    )
    print(json.dumps({"objective_score": score, "artifacts": artifacts}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
