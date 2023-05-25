"""Tests for the cost estimator."""
from src.cost import estimate_cost
from src.types import Prediction


def test_estimate_cost_with_usage():
    preds = [
        Prediction(example_id="1", response="hi", raw={"usage": {"prompt_tokens": 1000, "completion_tokens": 500}}),
    ]
    out = estimate_cost("gpt-3.5-turbo", preds)
    assert out["input_tokens"] == 1000.0
    assert out["output_tokens"] == 500.0
    # gpt-3.5-turbo: input 0.0015/1k + output 0.002/1k => 0.0015 + 0.001 = 0.0025
    assert abs(out["usd"] - 0.0025) < 1e-6


def test_estimate_cost_falls_back_when_usage_missing():
    preds = [Prediction(example_id="1", response="x" * 400, raw=None)]
    out = estimate_cost("gpt-3.5-turbo", preds)
    # 400 chars / 4 = 100 tokens, all output
    assert out["output_tokens"] == 100.0
    assert out["input_tokens"] == 0.0


def test_unknown_model_returns_zero_cost():
    preds = [Prediction(example_id="1", response="hi", raw={"usage": {"prompt_tokens": 10, "completion_tokens": 5}})]
    out = estimate_cost("totally-made-up-model", preds)
    assert out["usd"] == 0.0
