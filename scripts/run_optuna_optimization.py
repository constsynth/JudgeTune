from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge_optimizer.config import load_judge_config
from judge_optimizer.data import load_evaluation_dataset
from judge_optimizer.optimization import run_optuna_optimization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optuna generation-parameter optimization.")
    parser.add_argument("--judge-config", default="configs/judge/general_judge_v1.yaml")
    parser.add_argument("--search-space", default="configs/optuna/generation_search_space.yaml")
    parser.add_argument("--dataset", default="data/fixtures/classification_fixture.jsonl")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output-dir", default="experiments/optuna")
    args = parser.parse_args()

    judge_config = load_judge_config(args.judge_config)
    samples = load_evaluation_dataset(
        args.dataset,
        task_type=judge_config.task.type,
        split=args.split,
    )
    summary = run_optuna_optimization(
        samples=samples,
        judge_config=judge_config,
        search_space_path=args.search_space,
        n_trials=args.trials,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
