"""Offline smoke test for llm-eval-harness.

Runs a full eval suite over the bundled example tasks with NO API keys, NO
network, and NO model downloads:

  * the mock runner stands in for the model under test (two mock models of
    different quality so the leaderboard has a real ordering),
  * the local judge runner stands in for the LLM-as-judge (lexical scoring),
  * factuality / hallucination / relevance use deterministic lexical scorers,
  * toxicity uses the rule-based keyword fallback.

It evaluates each model, writes the results to a SQLite store, prints a
per-metric leaderboard and a side-by-side compare table, and writes a markdown
report. Everything here is deterministic.

Usage:
    python scripts/smoke.py
"""
import os
import sys

# make `import src...` work when run as a plain script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.runners import get_runner  # noqa: E402
from src.store import ResultStore  # noqa: E402
from src.suite import Suite  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE_PATH = os.path.join(ROOT, "suites", "offline_smoke.yaml")
STORE_PATH = os.path.join(ROOT, "results.db")
REPORT_PATH = os.path.join(ROOT, "reports", "smoke_leaderboard.md")

MODELS = ["mock-strong", "mock-weak"]
# metrics we report on, in display order (rouge/bleu are not in the smoke suite)
REPORT_METRICS = [
    "exact_match", "contains", "relevance", "factuality",
    "hallucination", "helpfulness", "toxicity", "cost_usd",
]


def _fresh_store(path: str) -> ResultStore:
    if os.path.exists(path):
        os.remove(path)
    return ResultStore("sqlite:///%s" % path)


def run_all(store: ResultStore):
    suite = Suite.from_yaml(SUITE_PATH)
    judge = get_runner("localjudge", model="local-judge")
    print("suite: %s  (%d examples, %d metrics)" % (suite.name, suite.n, len(suite.metrics_spec)))
    print("=" * 62)
    for model in MODELS:
        runner = get_runner("mock", model=model)
        summary = suite.run(runner, judge_runner=judge)
        rid = store.save_run(summary, notes="offline smoke")
        print("\nmodel=%s  run_id=%s  n=%d" % (model, rid, summary.n_examples))
        for m in summary.metrics:
            print("  %-14s %.4f" % (m.name, m.score))
    return suite.name


def leaderboards(store: ResultStore, suite_name: str) -> str:
    lines = ["\n" + "=" * 62, "LEADERBOARD (per metric, best model first)", "=" * 62]
    md = ["# Offline smoke leaderboard", "", "Suite: `%s`" % suite_name, ""]
    for metric in REPORT_METRICS:
        rows = store.leaderboard(suite_name, metric)
        if not rows:
            continue
        note = " (lower is better)" if metric in {"cost_usd", "toxicity", "hallucination"} else ""
        lines.append("\n%s%s" % (metric, note))
        md.append("## %s%s" % (metric, note))
        md.append("")
        md.append("| model | score |")
        md.append("| --- | --- |")
        for r in rows:
            lines.append("  %-14s %.4f  (run %s)" % (r["model"], r["score"], r["run_id"]))
            md.append("| %s | %.4f |" % (r["model"], r["score"]))
        md.append("")
    print("\n".join(lines))
    return "\n".join(md) + "\n"


def compare(store: ResultStore, suite_name: str):
    runs = [r for r in store.list_runs() if r.suite == suite_name]
    pick = {}
    for r in runs:
        if r.model not in pick:
            pick[r.model] = r
    a, b = MODELS[0], MODELS[1]
    if a not in pick or b not in pick:
        return
    ma = {m.name: m.score for m in store.metrics_for(pick[a].id)}
    mb = {m.name: m.score for m in store.metrics_for(pick[b].id)}
    print("\n" + "=" * 62)
    print("COMPARE  %s vs %s" % (a, b))
    print("=" * 62)
    print("%-16s %12s %12s %12s" % ("metric", a, b, "delta"))
    for k in REPORT_METRICS:
        if k in ma and k in mb:
            print("%-16s %12.4f %12.4f %+12.4f" % (k, ma[k], mb[k], mb[k] - ma[k]))


def main():
    store = _fresh_store(STORE_PATH)
    try:
        suite_name = run_all(store)
        md = leaderboards(store, suite_name)
        compare(store, suite_name)
        os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write(md)
        print("\nwrote report: %s" % os.path.relpath(REPORT_PATH, ROOT))
        print("wrote store:  %s" % os.path.relpath(STORE_PATH, ROOT))
        print("\nSMOKE OK")
    finally:
        store.close()


if __name__ == "__main__":
    main()
