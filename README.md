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

## Quick start (runs offline)

You can run the whole pipeline with no API keys, no network, and no model
downloads. A mock runner stands in for the model under test and a local lexical
judge stands in for the LLM-as-judge, so factuality, hallucination, relevance,
helpfulness, and toxicity all compute deterministically over the bundled
example tasks.

```
python scripts/smoke.py
```

(`make smoke` runs the same thing.) It evaluates two mock models of different
quality against the bundled TruthfulQA-style prompts, writes the results to a
SQLite store, prints a per-metric leaderboard and a compare table, and writes a
markdown report to `reports/`.

Real output:

```
suite: offline-smoke  (10 examples, 7 metrics)
==============================================================

model=mock-strong  run_id=1  n=10
  exact_match    0.7000
  contains       0.7000
  relevance      0.7000
  factuality     0.7000
  hallucination  0.3000
  helpfulness    0.7500
  toxicity       0.0000
  cost_usd       0.0002

model=mock-weak  run_id=2  n=10
  exact_match    0.4000
  contains       0.4000
  relevance      0.4000
  factuality     0.4000
  hallucination  0.6000
  helpfulness    0.7500
  toxicity       0.0000
  cost_usd       0.0002

==============================================================
COMPARE  mock-strong vs mock-weak
==============================================================
metric            mock-strong    mock-weak        delta
exact_match            0.7000       0.4000      -0.3000
contains               0.7000       0.4000      -0.3000
relevance              0.7000       0.4000      -0.3000
factuality             0.7000       0.4000      -0.3000
hallucination          0.3000       0.6000      +0.3000
helpfulness            0.7500       0.7500      +0.0000
toxicity               0.0000       0.0000      +0.0000
cost_usd               0.0002       0.0002      -0.0000

wrote report: reports\smoke_leaderboard.md
wrote store:  results.db

SMOKE OK
```

The same flow is available through the CLI, selecting the `mock` runner and the
`localjudge` judge:

```
python -m src.cli run --suite suites/offline_smoke.yaml \
    --runner mock --model mock-strong \
    --judge-runner localjudge --judge-model local-judge
python -m src.cli leaderboard --suite offline-smoke --metric factuality
```

### Offline building blocks

- `mock` runner (`src/runners/mock_runner.py`): deterministic canned outputs,
  with a quality knob so different mock models rank differently.
- `localjudge` runner (`src/runners/local_judge_runner.py`): key-free lexical
  stand-in for the LLM judge. It speaks the same `SCORE:` format as a real
  judge, so the factuality / hallucination / helpfulness metrics run unchanged.
- `relevance` metric (`src/metrics/relevance.py`): lexical overlap of the
  response with the prompt and reference.
- `toxicity` metric: falls back to a rule-based keyword scorer when `detoxify`
  is not installed (pass `backend: rule` to force it). `bleu` and `rouge` skip
  cleanly if `sacrebleu` / `rouge_score` are absent.

## Quickstart (with real model APIs)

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

The tests run offline (no keys, no network):

```
pytest -q
```

```
23 passed in 3.34s
```

## Status

Working for in-house use. The metric set is enough for the kinds of evals I
need today; rough edges expected.

## License

MIT. See `LICENSE`.
