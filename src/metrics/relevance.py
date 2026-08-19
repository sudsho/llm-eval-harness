"""Relevance metric (offline, deterministic).

A lexical, no-model scorer that estimates how on-topic a response is by token
overlap with the example's prompt and reference. Higher is better. Useful as a
key-free stand-in for an embedding relevance judge in offline smoke runs.
"""
from typing import List

from ..lexical import recall_overlap
from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


class Relevance(BaseMetric):
    name = "relevance"

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        pred_by_id = {p.example_id: p for p in predictions}
        scores = []
        for ex in examples:
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            target = ex.reference if ex.reference else ex.prompt
            # how much of the target's content the response actually touches
            scores.append(recall_overlap(target, p.response))
        avg = sum(scores) / len(scores) if scores else 0.0
        return MetricResult(name=self.name, score=avg, details={"n": len(scores)})
