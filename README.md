# JudgeTune

Minimal framework for optimizing LLM-as-a-Judge configurations.

The MVP supports:

- structured judge configs in YAML;
- LLM calls through `langchain-openai` against OpenRouter;
- robust JSON extraction and output validation;
- judge quality metrics for Krippendorff-alpha relative agreement and ranking ability;
- configurable composite objective;
- Optuna optimization of generation parameters for classification or paired ranking;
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

Rows used for relative-agreement evaluation must include `assessor_labels`
with at least two assessor labels per sample. Judge–gold and inter-assessor
agreement are both calculated with nominal Krippendorff's alpha.

### Ranking workflow

The ranking workflow evaluates a known better and worse output independently,
then reports the share of pairs for which the better output receives a strictly
higher ordinal score:

```bash
.venv/bin/python scripts/run_optuna_optimization.py \
  --judge-config configs/judge/ranking_judge_v1.yaml \
  --search-space configs/optuna/generation_search_space.yaml \
  --dataset data/fixtures/ranking_fixture.jsonl \
  --split dev \
  --trials 3
```

Each UTF-8 JSONL row requires:

- `pair_id`, `source_sample_id`, and `split`;
- `task_description` and `evaluation_criteria`;
- distinct, non-empty `better_output` and `worse_output` strings;
- optional `reference_output`, `context`, and object-valued `metadata`;
- optional `degradation` with `heuristic`, matching `source_sample_id`,
  integer `seed`, and object-valued `config`.

`generate_degraded_pairs` currently implements one controlled strategy,
`truncate_tail`, configured with a `retain_fraction` strictly between zero and
one. It preserves the source task, criteria, reference, context, metadata, and
split while recording the heuristic, seed, configuration, source ID, and pair
ID. Additional semantic or model-backed augmentation strategies are future
work, not current behavior.

Ranking artifacts contain pair predictions, degradation metadata, metrics, and
pair-level error analysis. Missing, malformed, non-finite, or out-of-range
scores are invalid; affected pairs remain in the ranking score denominator.
Use `dev` for optimization and `test` only for one final selected-configuration
evaluation.

For offline smoke tests:

```bash
.venv/bin/pytest
```
