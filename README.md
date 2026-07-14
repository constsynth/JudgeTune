# JudgeTune

Minimal framework for optimizing LLM-as-a-Judge configurations.

The MVP supports:

- structured judge configs in YAML;
- LLM calls through `langchain-openai` against OpenRouter;
- robust JSON extraction and output validation;
- classification metrics, including Cohen's kappa, macro/micro metrics, and Krippendorff's alpha;
- configurable composite objective;
- Optuna optimization of generation parameters;
- experiment artifacts for predictions, errors, metrics, and metadata.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Create `.env` with:

```bash
OPENROUTER_API_KEY=...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

## Run

```bash
.venv/bin/python scripts/run_optuna_optimization.py \
  --judge-config configs/judge/general_judge_v1.yaml \
  --search-space configs/optuna/generation_search_space.yaml \
  --dataset data/fixtures/classification_fixture.jsonl \
  --split dev \
  --trials 3
```

For offline smoke tests:

```bash
.venv/bin/pytest
```
