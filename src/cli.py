"""CLI dispatcher.

Usage:
    python -m src.cli run --suite suites/truthfulqa_mini.yaml \
        --runner openai --model gpt-3.5-turbo
"""
import argparse
import json
import sys

from .runners import get_runner
from .store import ResultStore
from .suite import Suite


def cmd_run(args):
    suite = Suite.from_yaml(args.suite)
    runner = get_runner(args.runner, model=args.model)
    judge_runner = None
    if args.judge_runner:
        # don't double-instantiate openai runner if judge backend == runner backend
        if args.judge_runner == args.runner and args.judge_model == args.model:
            judge_runner = runner
        else:
            judge_runner = get_runner(args.judge_runner, model=args.judge_model)
    summary = suite.run(runner, judge_runner=judge_runner)
    if args.store:
        store = ResultStore(args.store)
        rid = store.save_run(summary, notes=args.notes or "")
        print("saved run id=%s" % rid)
    print(json.dumps([m.__dict__ for m in summary.metrics], indent=2, default=str))


def cmd_leaderboard(args):
    store = ResultStore(args.store)
    rows = store.leaderboard(args.suite, args.metric)
    for r in rows:
        print("%-30s %.4f  (run %s)" % (r["model"], r["score"], r["run_id"]))


def cmd_compare(args):
    """Print a small per-metric table for two models on the same suite.

    Useful when you've just run model A and model B and want to eyeball deltas
    without spinning up the dashboard.
    """
    store = ResultStore(args.store)
    runs = [r for r in store.list_runs() if r.suite == args.suite]
    pick = {}
    for r in runs:
        if r.model in (args.model_a, args.model_b) and r.model not in pick:
            pick[r.model] = r
    if args.model_a not in pick or args.model_b not in pick:
        print("could not find both runs for suite=%s a=%s b=%s" % (args.suite, args.model_a, args.model_b))
        return
    a, b = pick[args.model_a], pick[args.model_b]
    ma = {m.name: m.score for m in store.metrics_for(a.id)}
    mb = {m.name: m.score for m in store.metrics_for(b.id)}
    keys = sorted(set(ma) | set(mb))
    print("%-20s %12s %12s %12s" % ("metric", args.model_a, args.model_b, "delta"))
    for k in keys:
        sa, sb = ma.get(k), mb.get(k)
        if sa is None or sb is None:
            continue
        print("%-20s %12.4f %12.4f %+12.4f" % (k, sa, sb, sb - sa))


def main(argv=None):
    p = argparse.ArgumentParser("llm-eval-harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="run a suite against a model")
    pr.add_argument("--suite", required=True)
    pr.add_argument("--runner", default="openai")
    pr.add_argument("--model", required=True)
    pr.add_argument("--judge-runner", default=None)
    pr.add_argument("--judge-model", default="gpt-3.5-turbo")
    pr.add_argument("--store", default="sqlite:///results.db")
    pr.add_argument("--notes", default="")
    pr.set_defaults(fn=cmd_run)

    pl = sub.add_parser("leaderboard")
    pl.add_argument("--suite", required=True)
    pl.add_argument("--metric", required=True)
    pl.add_argument("--store", default="sqlite:///results.db")
    pl.set_defaults(fn=cmd_leaderboard)

    pc = sub.add_parser("compare", help="compare metrics between two models on a suite")
    pc.add_argument("--suite", required=True)
    pc.add_argument("--model-a", required=True)
    pc.add_argument("--model-b", required=True)
    pc.add_argument("--store", default="sqlite:///results.db")
    pc.set_defaults(fn=cmd_compare)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
