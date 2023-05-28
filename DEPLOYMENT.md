# Deployment notes

## Local

```
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
python -m src.cli run --suite suites/truthfulqa_mini.yaml --runner openai --model gpt-3.5-turbo
uvicorn src.dashboard:app --reload --port 8000
```

The dashboard reads from the same `results.db` SQLite file that the CLI writes
to. Override the path with `LLM_EVAL_DB`.

## Docker

```
docker build -t llm-eval-harness .
docker run --rm -p 8000:8000 \
    -e OPENAI_API_KEY=$OPENAI_API_KEY \
    -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY \
    -v $PWD/results.db:/app/results.db \
    llm-eval-harness
```

## docker-compose

```
docker compose up
```

The compose file mounts the local working directory so that runs persist across
restarts. The dashboard is at http://localhost:8000.

## Cloud (rough notes)

- AWS: build the image, push to ECR, run on a single Fargate task with an EFS
  volume for the SQLite file. For anything heavier than personal use, swap
  SQLite for Postgres.
- GCP: same idea on Cloud Run, but Cloud Run is stateless, so the DB needs to
  live in Cloud SQL or a GCS-backed volume.
- Render / Fly.io: easiest path. Both work fine with the provided Dockerfile.

## Environment variables

| name              | required | description                          |
| ----------------- | -------- | ------------------------------------ |
| OPENAI_API_KEY    | for openai runner   | OpenAI key                |
| ANTHROPIC_API_KEY | for anthropic runner| Anthropic key             |
| HF_API_TOKEN      | for hf endpoint     | HuggingFace inference token |
| LLM_EVAL_DB       | no       | SQLAlchemy URL, defaults to sqlite:///results.db |

## Smoke test

After deploy, hit `/api/runs` to make sure the DB is reachable. An empty list
is fine. If you get a 500 the most common cause is that the SQLite file is in a
read-only path.
