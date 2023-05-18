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

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
