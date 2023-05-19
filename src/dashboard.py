"""FastAPI dashboard. Reads from the same SQLite results store and renders a leaderboard.

Run with:
    uvicorn src.dashboard:app --reload --port 8000
"""
import json
import os
from typing import Optional

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from .store import ResultStore

DB_URL = os.environ.get("LLM_EVAL_DB", "sqlite:///results.db")
TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")

app = FastAPI(title="llm-eval-harness")
templates = Jinja2Templates(directory=TEMPLATE_DIR)
_store = ResultStore(DB_URL)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    runs = _store.list_runs()
    return templates.TemplateResponse(
        "index.html", {"request": request, "runs": runs[:50]}
    )


@app.get("/leaderboard", response_class=HTMLResponse)
def leaderboard(
    request: Request,
    suite: str = Query(...),
    metric: str = Query(...),
):
    rows = _store.leaderboard(suite, metric)
    return templates.TemplateResponse(
        "leaderboard.html",
        {"request": request, "suite": suite, "metric": metric, "rows": rows},
    )


@app.get("/api/runs")
def api_runs():
    runs = _store.list_runs()
    return [r.dict() for r in runs]


@app.get("/api/leaderboard")
def api_leaderboard(suite: str, metric: str):
    return _store.leaderboard(suite, metric)


@app.get("/runs/{run_id}")
def run_detail(run_id: int):
    metrics = _store.metrics_for(run_id)
    return JSONResponse(
        [
            {
                "name": m.name,
                "score": m.score,
                "details": json.loads(m.details_json or "{}"),
            }
            for m in metrics
        ]
    )
