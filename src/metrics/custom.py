"""Custom-callable metric. Lets users plug in their own scoring fn."""
from typing import Callable, List

from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


class CustomMetric(BaseMetric):
    name = "custom"

    def __init__(self, fn: Callable[[Example, Prediction], float], name: str = "custom"):
        self.fn = fn
        self.name = name

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        pred_by_id = {p.example_id: p for p in predictions}
        scores = []
        for ex in examples:
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            scores.append(float(self.fn(ex, p)))
        avg = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, score=avg, details={"n": len(scores)})
