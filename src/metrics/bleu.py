"""BLEU metric, backed by sacrebleu."""
from typing import List

from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


class BLEU(BaseMetric):
    name = "bleu"

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        try:
            from sacrebleu import corpus_bleu
        except ImportError:
            # sacrebleu is optional; skip cleanly so offline runs don't crash.
            return MetricResult(name=self.name, score=0.0, details={"n": 0, "skipped": "sacrebleu not installed"})

        pred_by_id = {p.example_id: p for p in predictions}
        hyps, refs = [], []
        skipped = 0
        for ex in examples:
            ref = ex.reference
            # sacrebleu corpus_bleu raises if hyp or ref is empty / whitespace-only.
            # Skip these but track the count so it's visible in details.
            if ref is None or not str(ref).strip():
                skipped += 1
                continue
            p = pred_by_id.get(ex.id)
            if p is None or not p.response or not p.response.strip():
                skipped += 1
                continue
            hyps.append(p.response)
            refs.append(str(ref))
        if not hyps:
            return MetricResult(name=self.name, score=0.0, details={"n": 0, "skipped": skipped})
        bleu = corpus_bleu(hyps, [refs])
        return MetricResult(
            name=self.name,
            score=float(bleu.score),
            details={"n": len(hyps), "skipped": skipped, "bp": bleu.bp},
        )
