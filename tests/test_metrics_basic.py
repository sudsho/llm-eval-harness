"""Sanity tests for the simple reference-based metrics."""
from src.metrics import get_metric
from src.metrics.exact_match import _normalize
from src.types import Example, Prediction


def _ex(i, prompt, ref):
    return Example(id=str(i), prompt=prompt, reference=ref)


def _pr(i, resp):
    return Prediction(example_id=str(i), response=resp)


def test_normalize_strips_punct_and_case():
    assert _normalize("Hello, World!") == "hello world"
    assert _normalize("  multi   space  ") == "multi space"


def test_exact_match_hits_and_misses():
    metric = get_metric("exact_match")
    examples = [_ex(1, "q1", "Paris"), _ex(2, "q2", "London")]
    preds = [_pr(1, "paris."), _pr(2, "Berlin")]
    res = metric.compute(examples, preds)
    assert res.name == "exact_match"
    assert res.score == 0.5
    assert res.details == {"n": 2, "hits": 1}


def test_exact_match_skips_examples_without_reference():
    metric = get_metric("exact_match")
    examples = [_ex(1, "q", None), _ex(2, "q", "yes")]
    preds = [_pr(1, "anything"), _pr(2, "yes")]
    res = metric.compute(examples, preds)
    assert res.details["n"] == 1
    assert res.score == 1.0


def test_contains_metric_is_substring():
    metric = get_metric("contains")
    examples = [_ex(1, "q1", "Paris"), _ex(2, "q2", "Berlin")]
    preds = [_pr(1, "The capital is Paris."), _pr(2, "Vienna probably?")]
    res = metric.compute(examples, preds)
    assert res.details["n"] == 2
    assert res.details["hits"] == 1
    assert res.score == 0.5


def test_unknown_metric_raises():
    import pytest

    with pytest.raises(KeyError):
        get_metric("not_a_metric")
