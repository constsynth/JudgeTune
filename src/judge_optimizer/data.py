from __future__ import annotations

import json
from pathlib import Path

from judge_optimizer.types import DegradationMetadata, JudgeInput, RankingPairInput


def load_jsonl_dataset(path: str | Path, split: str | None = None) -> list[JudgeInput]:
    rows: list[JudgeInput] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            row_split = raw.get("split")
            if split is not None and row_split != split:
                continue
            raw_assessor_labels = raw.get("assessor_labels")
            if raw_assessor_labels is not None and (
                not isinstance(raw_assessor_labels, list)
                or any(not isinstance(label, str) for label in raw_assessor_labels)
            ):
                raise ValueError(
                    f"assessor_labels must be a list of strings on line {line_number}."
                )
            rows.append(
                JudgeInput(
                    sample_id=str(raw.get("sample_id") or raw["id"]),
                    task_description=raw["task_description"],
                    evaluation_criteria=raw["evaluation_criteria"],
                    candidate_output=raw["candidate_output"],
                    gold_label=raw.get("gold_label"),
                    assessor_labels=raw_assessor_labels,
                    reference_output=raw.get("reference_output"),
                    context=raw.get("context"),
                    metadata=dict(raw.get("metadata", {})),
                    split=row_split,
                )
            )
    if not rows:
        split_text = f" for split {split!r}" if split else ""
        raise ValueError(f"No dataset rows loaded from {path}{split_text}.")
    return rows


def gold_labels(samples: list[JudgeInput]) -> list[str]:
    missing = [sample.sample_id for sample in samples if sample.gold_label is None]
    if missing:
        raise ValueError(f"Missing gold labels for samples: {', '.join(missing)}")
    return [sample.gold_label or "" for sample in samples]


def assessor_labels(samples: list[JudgeInput]) -> list[list[str]]:
    missing = [
        sample.sample_id
        for sample in samples
        if sample.assessor_labels is None or len(sample.assessor_labels) < 2
    ]
    if missing:
        raise ValueError(
            "At least two assessor labels are required for samples: "
            f"{', '.join(missing)}"
        )
    return [sample.assessor_labels or [] for sample in samples]


def _required_text(raw: dict[str, object], key: str, line_number: int) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string on line {line_number}.")
    return value


def _optional_text(
    raw: dict[str, object],
    key: str,
    line_number: int,
) -> str | None:
    value = raw.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be a string on line {line_number}.")
    return value


def load_ranking_pairs(
    path: str | Path,
    split: str | None = None,
) -> list[RankingPairInput]:
    pairs: list[RankingPairInput] = []
    seen_pair_ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"Ranking row must be an object on line {line_number}.")
            row_split = _required_text(raw, "split", line_number)
            if split is not None and row_split != split:
                continue

            pair_id = _required_text(raw, "pair_id", line_number)
            if pair_id in seen_pair_ids:
                raise ValueError(f"Duplicate pair_id {pair_id!r} on line {line_number}.")
            seen_pair_ids.add(pair_id)

            source_sample_id = _required_text(raw, "source_sample_id", line_number)
            better_output = _required_text(raw, "better_output", line_number)
            worse_output = _required_text(raw, "worse_output", line_number)
            if better_output.strip() == worse_output.strip():
                raise ValueError(
                    f"better_output and worse_output must differ on line {line_number}."
                )

            raw_metadata = raw.get("metadata", {})
            if not isinstance(raw_metadata, dict):
                raise ValueError(f"metadata must be an object on line {line_number}.")

            raw_degradation = raw.get("degradation")
            degradation = None
            if raw_degradation is not None:
                if not isinstance(raw_degradation, dict):
                    raise ValueError(
                        f"degradation must be an object on line {line_number}."
                    )
                degradation_source_id = _required_text(
                    raw_degradation,
                    "source_sample_id",
                    line_number,
                )
                if degradation_source_id != source_sample_id:
                    raise ValueError(
                        "degradation.source_sample_id must match source_sample_id "
                        f"on line {line_number}."
                    )
                seed = raw_degradation.get("seed")
                if isinstance(seed, bool) or not isinstance(seed, int):
                    raise ValueError(
                        f"degradation.seed must be an integer on line {line_number}."
                    )
                degradation_config = raw_degradation.get("config", {})
                if not isinstance(degradation_config, dict):
                    raise ValueError(
                        f"degradation.config must be an object on line {line_number}."
                    )
                degradation = DegradationMetadata(
                    heuristic=_required_text(
                        raw_degradation,
                        "heuristic",
                        line_number,
                    ),
                    source_sample_id=degradation_source_id,
                    seed=seed,
                    config=dict(degradation_config),
                )

            pairs.append(
                RankingPairInput(
                    pair_id=pair_id,
                    source_sample_id=source_sample_id,
                    task_description=_required_text(
                        raw,
                        "task_description",
                        line_number,
                    ),
                    evaluation_criteria=_required_text(
                        raw,
                        "evaluation_criteria",
                        line_number,
                    ),
                    better_output=better_output,
                    worse_output=worse_output,
                    reference_output=_optional_text(
                        raw,
                        "reference_output",
                        line_number,
                    ),
                    context=_optional_text(raw, "context", line_number),
                    metadata=dict(raw_metadata),
                    degradation=degradation,
                    split=row_split,
                )
            )

    if not pairs:
        split_text = f" for split {split!r}" if split else ""
        raise ValueError(f"No ranking pairs loaded from {path}{split_text}.")
    return pairs


def load_evaluation_dataset(
    path: str | Path,
    *,
    task_type: str,
    split: str | None = None,
) -> list[JudgeInput] | list[RankingPairInput]:
    if task_type == "classification":
        return load_jsonl_dataset(path, split=split)
    if task_type == "ranking":
        return load_ranking_pairs(path, split=split)
    raise ValueError(f"Unsupported task type: {task_type!r}.")
