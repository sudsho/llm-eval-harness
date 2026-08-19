"""Persistence for eval results.

Uses SQLModel on top of SQLite. Each "run" is one (suite, model) pair.
Each metric value lives in its own row so we can plot trends over time.
"""
import json
from datetime import datetime
from typing import List, Optional

from sqlmodel import Field, Session, SQLModel, create_engine, select

from .types import MetricResult, RunSummary


class Run(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    suite: str
    model: str
    n_examples: int = 0
    started_at: str = ""
    finished_at: str = ""
    notes: str = ""


class MetricRow(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="run.id")
    name: str
    score: float
    details_json: str = ""


class ResultStore:
    def __init__(self, url: str = "sqlite:///results.db"):
        self.url = url
        self.engine = create_engine(url, echo=False)
        SQLModel.metadata.create_all(self.engine)

    def close(self) -> None:
        """Dispose the engine and release the SQLite file handle.

        Without this the connection pool keeps the .db file open, which on
        Windows blocks anything that tries to delete it afterwards.
        """
        self.engine.dispose()

    def __enter__(self) -> "ResultStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def save_run(self, summary: RunSummary, notes: str = "") -> int:
        with Session(self.engine) as ses:
            r = Run(
                suite=summary.suite,
                model=summary.model,
                n_examples=summary.n_examples,
                started_at=summary.started_at or datetime.utcnow().isoformat(),
                finished_at=summary.finished_at or datetime.utcnow().isoformat(),
                notes=notes,
            )
            ses.add(r)
            ses.commit()
            ses.refresh(r)
            for m in summary.metrics:
                ses.add(
                    MetricRow(
                        run_id=r.id,
                        name=m.name,
                        score=float(m.score),
                        details_json=json.dumps(m.details, default=str),
                    )
                )
            ses.commit()
            return r.id

    def list_runs(self) -> List[Run]:
        with Session(self.engine) as ses:
            return list(ses.exec(select(Run).order_by(Run.id.desc())))

    def metrics_for(self, run_id: int) -> List[MetricRow]:
        with Session(self.engine) as ses:
            return list(ses.exec(select(MetricRow).where(MetricRow.run_id == run_id)))

    def leaderboard(self, suite: str, metric_name: str) -> List[dict]:
        """Return [{model, score}, ...] ordered desc, latest score per model.

        Cost-style metrics (lower is better) are sorted ascending instead.
        """
        lower_is_better = metric_name in {"cost_usd", "toxicity", "hallucination", "latency_ms"}
        with Session(self.engine) as ses:
            runs = list(ses.exec(select(Run).where(Run.suite == suite).order_by(Run.id.desc())))
            seen = set()
            rows = []
            for r in runs:
                if r.model in seen:
                    continue
                ms = list(
                    ses.exec(
                        select(MetricRow).where(
                            MetricRow.run_id == r.id, MetricRow.name == metric_name
                        )
                    )
                )
                if not ms:
                    continue
                # Pick the latest matching row by id rather than blindly the first;
                # avoids an old shadow row winning if a run was edited.
                ms.sort(key=lambda m: m.id or 0, reverse=True)
                seen.add(r.model)
                rows.append(
                    {
                        "model": r.model,
                        "score": ms[0].score,
                        "run_id": r.id,
                        "started_at": r.started_at,
                    }
                )
            rows.sort(key=lambda x: x["score"], reverse=not lower_is_better)
            return rows
