from __future__ import annotations

import json
import math
import re
from typing import Any

from judge_optimizer.types import JudgePrediction


_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def _extract_json_text(raw_response: str) -> str:
    text = raw_response.strip()
    if not text:
        raise ValueError("empty_response")

    fenced = _FENCED_BLOCK_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or start > end:
        raise ValueError("json_object_not_found")
    return text[start : end + 1]


def normalize_label(label: Any, normalization: dict[str, str]) -> str | None:
    if label is None:
        return None
    normalized = str(label).strip().lower()
    return normalization.get(normalized, normalized)


def parse_judge_response(
    *,
    sample_id: str,
    raw_response: str,
    valid_labels: set[str],
    label_normalization: dict[str, str] | None = None,
    latency_seconds: float | None = None,
    require_label: bool = True,
    require_score: bool = False,
    score_min: float | None = None,
    score_max: float | None = None,
) -> JudgePrediction:
    label_normalization = label_normalization or {}
    try:
        json_text = _extract_json_text(raw_response)
        parsed = json.loads(json_text)
    except Exception as exc:
        return JudgePrediction(
            sample_id=sample_id,
            label=None,
            score=None,
            reasoning=None,
            confidence=None,
            raw_response=raw_response,
            parse_error=str(exc),
            latency_seconds=latency_seconds,
        )

    parse_error = None
    label = normalize_label(parsed.get("label"), label_normalization)
    if require_label:
        if label is None:
            parse_error = "missing_label"
        elif label not in valid_labels:
            parse_error = f"invalid_label:{label}"
            label = None
    else:
        label = None

    raw_score = parsed.get("score")
    score = None
    if raw_score is None:
        if require_score:
            parse_error = parse_error or "missing_score"
    else:
        try:
            if isinstance(raw_score, bool):
                raise TypeError
            score = float(raw_score)
        except (TypeError, ValueError):
            score = None
            parse_error = parse_error or "invalid_score"
        if score is not None and not math.isfinite(score):
            score = None
            parse_error = parse_error or "invalid_score"
        if score is not None and (
            (score_min is not None and score < score_min)
            or (score_max is not None and score > score_max)
        ):
            score = None
            parse_error = parse_error or "score_out_of_range"

    confidence = parsed.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = None
            parse_error = parse_error or "invalid_confidence"

    return JudgePrediction(
        sample_id=sample_id,
        label=label if not require_label or parse_error is None else None,
        score=score,
        reasoning=parsed.get("reasoning"),
        confidence=confidence,
        raw_response=raw_response,
        parse_error=parse_error,
        parsed_output=parsed,
        latency_seconds=latency_seconds,
    )
