from __future__ import annotations

import os
import time
from typing import Protocol

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from judge_optimizer.parsing import parse_judge_response
from judge_optimizer.types import JudgeGenerationConfig, JudgeInput, JudgePrediction, JudgePromptConfig


class Judge(Protocol):
    def predict(self, sample: JudgeInput) -> JudgePrediction:
        ...


class LangChainOpenRouterJudge:
    def __init__(
        self,
        *,
        generation_config: JudgeGenerationConfig,
        prompt_config: JudgePromptConfig,
        valid_labels: set[str],
        label_normalization: dict[str, str],
        require_label: bool = True,
        require_score: bool = False,
        score_min: float | None = None,
        score_max: float | None = None,
    ) -> None:
        load_dotenv()
        if generation_config.provider != "openrouter":
            raise ValueError("Supports provider='openrouter' only now.")

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing. Add it to .env.")

        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        extra_body = {}
        if generation_config.top_k is not None:
            extra_body["top_k"] = generation_config.top_k

        self._llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=generation_config.model,
            temperature=generation_config.temperature,
            top_p=generation_config.top_p,
            max_completion_tokens=generation_config.max_tokens,
            extra_body=extra_body or None,
        )
        self._prompt_config = prompt_config
        self._valid_labels = valid_labels
        self._label_normalization = label_normalization
        self._require_label = require_label
        self._require_score = require_score
        self._score_min = score_min
        self._score_max = score_max

    def predict(self, sample: JudgeInput) -> JudgePrediction:
        user_prompt = _build_user_prompt(sample)
        started = time.perf_counter()
        response = self._llm.invoke(
            [
                ("system", self._prompt_config.system_prompt),
                ("human", user_prompt),
            ]
        )
        latency_seconds = time.perf_counter() - started
        raw_response = str(response.content)
        return parse_judge_response(
            sample_id=sample.sample_id,
            raw_response=raw_response,
            valid_labels=self._valid_labels,
            label_normalization=self._label_normalization,
            latency_seconds=latency_seconds,
            require_label=self._require_label,
            require_score=self._require_score,
            score_min=self._score_min,
            score_max=self._score_max,
        )


def _build_user_prompt(sample: JudgeInput) -> str:
    parts = [
        f"Sample ID: {sample.sample_id}",
        f"Task description:\n{sample.task_description}",
        f"Evaluation criteria:\n{sample.evaluation_criteria}",
        f"Candidate output:\n{sample.candidate_output}",
    ]
    if sample.reference_output:
        parts.append(f"Reference output:\n{sample.reference_output}")
    if sample.context:
        parts.append(f"Context:\n{sample.context}")
    return "\n\n".join(parts)
