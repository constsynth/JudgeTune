from __future__ import annotations


def compute_objective_score(
    metrics: dict[str, float],
    weights: dict[str, float],
    penalties: dict[str, float] | None = None,
) -> float:
    penalties = penalties or {}
    score = sum(float(weight) * float(metrics.get(metric_name, 0.0)) for metric_name, weight in weights.items())

    score -= float(penalties.get("invalid_output_penalty", 0.0)) * float(metrics.get("invalid_output_rate", 0.0))
    score -= float(penalties.get("parse_error_penalty", 0.0)) * float(metrics.get("parse_error_rate", 0.0))
    score -= float(penalties.get("cost_penalty_weight", 0.0)) * float(metrics.get("cost", 0.0))
    score -= float(penalties.get("latency_penalty_weight", 0.0)) * float(metrics.get("latency_seconds_mean", 0.0))
    return float(score)
