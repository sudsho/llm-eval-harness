"""Exact-match metric. Compares response to reference, after normalisation."""
import re
import string
from typing import List

from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


def _normalize(s: str) -> str:
    s = s.lower().strip()
    # strip punctuation and collapse whitespace
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s)
    return s


class ExactMatch(BaseMetric):
    name = "exact_match"

    def __init__(self, normalize: bool = True):
        self.normalize = normalize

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
            ref = _normalize(ex.reference) if self.normalize else ex.reference
            resp = _normalize(p.response) if self.normalize else p.response
            if ref == resp:
                hit += 1
            n += 1
        score = (hit / n) if n else 0.0
        return MetricResult(name=self.name, score=score, details={"n": n, "hits": hit})
