# llm-eval-harness

A framework for running evaluations against large language models.

## Why

Every team building on top of GPT-4 / Claude / open models ends up writing the same harness over again:
load a dataset, hit an API for each example, score the response somehow, dump the numbers into a file.
This repo is my attempt to factor that out.

## Goals

- Provide a small set of metrics that cover the common cases:
  - **Factuality** — does the response match a ground-truth answer?
  - **Toxicity** — is the output harmful?
  - **Hallucination** — does the response contain claims not supported by a reference?
  - **Helpfulness** — is the response actually useful?
  - **Task-specific** — BLEU / ROUGE for summarisation, exact-match / accuracy for classification.
- Support multiple model backends (OpenAI, Anthropic, HuggingFace endpoints, local).
- Run an "eval suite" defined in a YAML file.
- Persist results so they can be compared across runs and across models.
- Show a leaderboard.

## Status

very early. nothing here yet.
