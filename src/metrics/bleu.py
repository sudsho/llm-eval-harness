"""BLEU metric, backed by sacrebleu."""
from typing import List

from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


class BLEU(BaseMetric):
    name = "bleu"

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        from sacrebleu import corpus_bleu

        pred_by_id = {p.example_id: p for p in predictions}
        hyps, refs = [], []
        for ex in examples:
            if ex.reference is None:
                continue
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            hyps.append(p.response)
            refs.append(ex.reference)
        if not hyps:
            return MetricResult(name=self.name, score=0.0, details={"n": 0})
        bleu = corpus_bleu(hyps, [refs])
        return MetricResult(
            name=self.name,
            score=float(bleu.score),
            details={"n": len(hyps), "bp": bleu.bp},
        )
