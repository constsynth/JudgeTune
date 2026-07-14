from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a compact markdown report from an experiment summary.")
    parser.add_argument("summary", help="Path to experiments/optuna/<id>/summary.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best = summary["best_artifacts"]
    metrics = best["metrics"]
    lines = [
        f"# Experiment {summary['experiment_id']}",
        "",
        f"- Judge: {summary['judge_name']}",
        f"- Prompt: {summary['prompt_id']}",
        f"- Seed: {summary['seed']}",
        f"- Best trial: {summary['best_trial']}",
        f"- Objective score: {summary['best_value']:.6f}",
        f"- Predictions: {best['predictions_path']}",
        f"- Error analysis: {best['error_analysis_path']}",
        "",
        "## Main Metrics",
        "",
    ]
    for name in [
        "cohen_kappa",
        "krippendorff_alpha",
        "accuracy",
        "f1_macro",
        "f1_micro",
        "invalid_output_rate",
        "parse_error_rate",
    ]:
        lines.append(f"- {name}: {metrics.get(name, 0.0):.6f}")

    output_path = Path(args.output) if args.output else summary_path.with_suffix(".md")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(output_path))


if __name__ == "__main__":
    main()
