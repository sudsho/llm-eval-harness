"""ROUGE-L (default) metric backed by rouge_score."""
from typing import List

from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


class ROUGE(BaseMetric):
    name = "rouge"

    def __init__(self, variant: str = "rougeL"):
        self.variant = variant

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer([self.variant], use_stemmer=True)
        pred_by_id = {p.example_id: p for p in predictions}
        f_scores = []
        for ex in examples:
            if ex.reference is None:
                continue
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            s = scorer.score(ex.reference, p.response)
            f_scores.append(s[self.variant].fmeasure)
        score = sum(f_scores) / len(f_scores) if f_scores else 0.0
        return MetricResult(
            name=self.name + "_" + self.variant,
            score=score,
            details={"n": len(f_scores)},
        )
