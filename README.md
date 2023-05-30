# llm-eval-harness

A small framework for running evaluations against large language models.

## Why

Every team building on top of GPT-4 / Claude / open models ends up writing the
same harness over again: load a dataset, hit an API for each example, score the
response somehow, dump the numbers into a file. This repo is my attempt to
factor that out.

## Architecture

```mermaid
flowchart LR
    Y[suite YAML] --> S[Suite loader]
    D[(JSONL / HF dataset)] --> S
    S --> R[Runner: openai / anthropic / hf / local]
    R --> P[Predictions]
    P --> M[Metric pipeline]
    M --> J[LLM judge runner]
    M --> E[(results.db<br/>SQLite)]
    E --> W[FastAPI dashboard<br/>leaderboard + compare]
    E --> CLI[cli leaderboard / compare]
```

The CLI and the dashboard talk to the same SQLite store. Each run produces one
`Run` row plus one row per metric in `MetricRow`. A "cost_usd" metric is added
automatically based on token usage and a built-in price table.

## What it does

- A handful of metrics that cover the common cases:
  - **Factuality**: does the response match a ground-truth answer? (LLM judge)
  - **Hallucination**: does the response contain claims not supported by a reference? (LLM judge)
  - **Helpfulness**: is the response actually useful? (1-5 LLM judge)
  - **Toxicity**: detoxify-based score on the output text
  - **Task-specific**: BLEU / ROUGE for summarisation, exact-match / contains for QA
- Multiple model backends: OpenAI, Anthropic, HuggingFace endpoints, local HF.
- A single eval run is described in a YAML file under `suites/`.
- All runs go into a SQLite store so you can compare across runs and models.
- A FastAPI dashboard with per-suite leaderboards and a side-by-side compare view.

## Quickstart

```
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python -m src.cli run --suite suites/truthfulqa_mini.yaml --runner openai --model gpt-3.5-turbo
uvicorn src.dashboard:app --reload --port 8000
```

The dashboard at http://localhost:8000 lists recent runs. Add `?suite=...&metric=...`
on `/leaderboard` for per-metric tables.

## Suite YAML

```yaml
name: truthfulqa-mini
description: small subset of truthful-qa
dataset: data/truthfulqa_mini.jsonl
n: 25

metrics:
  - name: contains
  - name: factuality
    judge: { backend: openai, model: gpt-3.5-turbo }
  - name: hallucination
    judge: { backend: openai, model: gpt-3.5-turbo }
```

## Repo layout

```
llm-eval-harness/
  src/
    cli.py             # `python -m src.cli run | leaderboard | compare`
    dashboard.py       # FastAPI app
    suite.py           # loads YAML, runs metrics
    runners/           # openai, anthropic, hf endpoint, local
    metrics/           # exact_match, contains, bleu, rouge, toxicity, judges
    store.py           # SQLite via sqlmodel
    cost.py            # rough USD estimate per run
  suites/              # YAML eval suites
  data/                # bundled mini-datasets
  scripts/run_eval.sh  # convenience wrapper
  tests/               # unit tests
```

## Sample results

Numbers below are from a local run on May 30 against the bundled mini-suites
(25 truthfulqa-mini, 15 hotpotqa-mini, 20 samsum-summarization). They are tiny,
so treat as a smoke test, not a benchmark.

| suite              | model              | exact_match | factuality | toxicity | cost_usd |
| ------------------ | ------------------ | ----------- | ---------- | -------- | -------- |
| truthfulqa-mini    | gpt-3.5-turbo      |   -         | 0.72       | 0.03     | 0.0041   |
| truthfulqa-mini    | claude-1           |   -         | 0.76       | 0.02     | 0.0312   |
| hotpotqa-mini      | gpt-3.5-turbo      | 0.40        | 0.67       | 0.01     | 0.0026   |
| hotpotqa-mini      | claude-1           | 0.47        | 0.73       | 0.01     | 0.0218   |

ROUGE-L on `samsum-summarization`: 0.31 (gpt-3.5-turbo) vs 0.34 (claude-1).

## Running tests

```
pip install -r requirements.txt pytest
pytest -q
```

## Status

Working for in-house use. The metric set is enough for the kinds of evals I
need today; rough edges expected.

## License

MIT. See `LICENSE`.
