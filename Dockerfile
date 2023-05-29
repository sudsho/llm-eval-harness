FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Non-root user. The result DB lives in /data so it's easy to mount in.
RUN groupadd -r app && useradd -r -g app app \
    && mkdir -p /data && chown -R app:app /data /app
ENV LLM_EVAL_DB=sqlite:////data/results.db
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/runs >/dev/null || exit 1

CMD ["uvicorn", "src.dashboard:app", "--host", "0.0.0.0", "--port", "8000"]
