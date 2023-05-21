#!/usr/bin/env bash
# Wrapper around `python -m src.cli run`. Loops over a list of suites
# and writes everything into the same SQLite store so the dashboard
# picks them up.
#
# Usage:
#   ./scripts/run_eval.sh openai gpt-3.5-turbo
#   ./scripts/run_eval.sh anthropic claude-1
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 <runner> <model>" >&2
    exit 1
fi

RUNNER="$1"
MODEL="$2"
STORE="${LLM_EVAL_DB:-sqlite:///results.db}"
SUITES=(
    "suites/truthfulqa_mini.yaml"
    "suites/hotpotqa_mini.yaml"
    "suites/samsum_summarization.yaml"
)

for s in "${SUITES[@]}"; do
    echo ">> running $s on $RUNNER:$MODEL"
    python -m src.cli run \
        --suite "$s" \
        --runner "$RUNNER" \
        --model "$MODEL" \
        --judge-runner openai \
        --judge-model gpt-3.5-turbo \
        --store "$STORE" \
        --notes "$(date +'%Y-%m-%d')"
done

echo
echo "done. start the dashboard with:"
echo "  uvicorn src.dashboard:app --reload --port 8000"
