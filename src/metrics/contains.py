"""Contains metric. True if response contains the reference (case insensitive)."""
from typing import List

from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


class Contains(BaseMetric):
    name = "contains"

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        pred_by_id = {p.example_id: p for p in predictions}
        n = 0
        hit = 0
        for ex in examples:
            if ex.reference is None:
                continue
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            if ex.reference.lower() in p.response.lower():
                hit += 1
            n += 1
        score = (hit / n) if n else 0.0
        return MetricResult(name=self.name, score=score, details={"n": n, "hits": hit})
