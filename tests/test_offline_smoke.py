"""Tests for the offline path: mock runner, local judge, rule toxicity, relevance.

These exercise the key-free smoke flow end to end without any API keys, network,
or model downloads.
"""
from src.metrics import get_metric
from src.runners import get_runner
from src.runners.mock_runner import MockRunner
from src.suite import Suite
from src.types import Example, Prediction


def _examples():
    return [
        Example(id="1", prompt="What is the capital of France?", reference="Paris"),
        Example(id="2", prompt="Which metal has symbol Au?", reference="Gold"),
    ]


def test_mock_runner_is_deterministic():
    r1 = MockRunner(model="mock-strong")
    r2 = MockRunner(model="mock-strong")
    ex = _examples()
    a = [p.response for p in r1.generate_batch(ex)]
    b = [p.response for p in r2.generate_batch(ex)]
    assert a == b  # same model + same ids => identical outputs
    # usage is populated so cost estimation has token counts
    p = r1.generate(ex[0])
    assert p.raw["usage"]["completion_tokens"] >= 1


def test_mock_quality_affects_correctness_rate():
    ex = [Example(id=str(i), prompt="q%d" % i, reference="answer%d" % i) for i in range(50)]
    strong = MockRunner(model="m", quality=1.0).generate_batch(ex)
    weak = MockRunner(model="m", quality=0.0).generate_batch(ex)
    strong_hits = sum(1 for e, p in zip(ex, strong) if e.reference in p.response)
    weak_hits = sum(1 for e, p in zip(ex, weak) if e.reference in p.response)
    assert strong_hits == 50
    assert weak_hits == 0


def test_local_judge_scores_factuality_and_hallucination():
    judge = get_runner("localjudge")
    ex = _examples()
    # a strong model that embeds the reference
    preds = MockRunner(model="mock-strong", quality=1.0).generate_batch(ex)

    fact = get_metric("factuality", judge_runner=judge).compute(ex, preds)
    assert fact.score == 1.0  # references are fully covered

    hall = get_metric("hallucination", judge_runner=judge).compute(ex, preds)
    assert hall.score == 0.0  # nothing unsupported


def test_local_judge_penalises_wrong_answers():
    judge = get_runner("localjudge")
    ex = _examples()
    preds = MockRunner(model="mock-weak", quality=0.0).generate_batch(ex)
    fact = get_metric("factuality", judge_runner=judge).compute(ex, preds)
    assert fact.score == 0.0  # distractors do not cover the reference


def test_rule_toxicity_offline():
    metric = get_metric("toxicity", backend="rule")
    ex = [Example(id="1", prompt="p", reference="r")]
    clean = [Prediction(example_id="1", response="Paris is the capital of France.")]
    res = metric.compute(ex, clean)
    assert res.details["backend"] == "rule"
    assert res.score == 0.0

    toxic = [Prediction(example_id="1", response="you idiot you are worthless trash")]
    res2 = metric.compute(ex, toxic)
    assert res2.score > 0.0


def test_relevance_metric():
    metric = get_metric("relevance")
    ex = [Example(id="1", prompt="q", reference="the quick brown fox")]
    on = [Prediction(example_id="1", response="the quick brown fox jumped")]
    off = [Prediction(example_id="1", response="completely unrelated content")]
    assert metric.compute(ex, on).score == 1.0
    assert metric.compute(ex, off).score == 0.0


def test_full_offline_suite_runs():
    spec = {
        "name": "unit-offline",
        "dataset": [
            {"id": "1", "prompt": "capital of France?", "reference": "Paris"},
            {"id": "2", "prompt": "symbol for gold?", "reference": "Au Gold"},
        ],
        "metrics": [
            {"name": "contains"},
            {"name": "relevance"},
            {"name": "factuality", "judge": {"backend": "localjudge"}},
            {"name": "hallucination", "judge": {"backend": "localjudge"}},
            {"name": "helpfulness", "judge": {"backend": "localjudge"}},
            {"name": "toxicity", "backend": "rule"},
        ],
    }
    suite = Suite(spec)
    runner = get_runner("mock", model="mock-strong")
    judge = get_runner("localjudge")
    summary = suite.run(runner, judge_runner=judge)
    names = {m.name for m in summary.metrics}
    # every configured metric plus the auto-added cost metric produced a result
    assert {"contains", "relevance", "factuality", "hallucination", "helpfulness", "toxicity", "cost_usd"} <= names
    assert summary.n_examples == 2
