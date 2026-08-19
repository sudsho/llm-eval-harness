"""Tests for the SQLite-backed result store."""
import os
import tempfile

from src.store import ResultStore
from src.types import MetricResult, RunSummary


def _summary(suite: str, model: str, score: float):
    return RunSummary(
        suite=suite,
        model=model,
        n_examples=10,
        metrics=[
            MetricResult(name="exact_match", score=score, details={"n": 10}),
            MetricResult(name="cost_usd", score=0.001 * score, details={"usd": 0.001 * score}),
        ],
    )


def _make_store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return ResultStore("sqlite:///%s" % path), path


def test_save_and_list():
    store, path = _make_store()
    try:
        rid = store.save_run(_summary("s1", "m1", 0.5))
        assert isinstance(rid, int) and rid > 0
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].suite == "s1"
        ms = store.metrics_for(rid)
        names = sorted(m.name for m in ms)
        assert names == ["cost_usd", "exact_match"]
    finally:
        store.close()
        os.remove(path)


def test_leaderboard_orders_higher_is_better():
    store, path = _make_store()
    try:
        store.save_run(_summary("s1", "m1", 0.4))
        store.save_run(_summary("s1", "m2", 0.9))
        store.save_run(_summary("s1", "m3", 0.6))
        rows = store.leaderboard("s1", "exact_match")
        scores = [r["score"] for r in rows]
        assert scores == sorted(scores, reverse=True)
        assert rows[0]["model"] == "m2"
    finally:
        store.close()
        os.remove(path)


def test_leaderboard_lower_is_better_for_cost():
    store, path = _make_store()
    try:
        store.save_run(_summary("s1", "m1", 0.4))
        store.save_run(_summary("s1", "m2", 0.9))
        rows = store.leaderboard("s1", "cost_usd")
        scores = [r["score"] for r in rows]
        assert scores == sorted(scores)
    finally:
        store.close()
        os.remove(path)
