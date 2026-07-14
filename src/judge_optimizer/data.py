from __future__ import annotations

import json
from pathlib import Path

from judge_optimizer.types import JudgeInput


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
            rows.append(
                JudgeInput(
                    sample_id=str(raw.get("sample_id") or raw["id"]),
                    task_description=raw["task_description"],
                    evaluation_criteria=raw["evaluation_criteria"],
                    candidate_output=raw["candidate_output"],
                    gold_label=raw.get("gold_label"),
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
