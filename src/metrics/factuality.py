"""LLM-as-judge factuality metric. Higher is better (1 = factually consistent)."""
from typing import List

from ..judge_prompts import FACTUALITY_PROMPT
from ..types import Example, MetricResult, Prediction
from .base import BaseMetric
from .hallucination import parse_judge_output


class FactualityJudge(BaseMetric):
    name = "factuality"

    def __init__(self, judge_runner=None, prompt_template: str = FACTUALITY_PROMPT):
        self.judge_runner = judge_runner
        self.prompt_template = prompt_template

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        if self.judge_runner is None:
            raise RuntimeError("FactualityJudge needs a judge_runner")
        pred_by_id = {p.example_id: p for p in predictions}
        n = 0
        ok = 0
        for ex in examples:
            if ex.reference is None:
                continue
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            jprompt = self.prompt_template.format(
                question=ex.prompt, reference=ex.reference, response=p.response
            )
            judge_pred = self.judge_runner.generate(
                Example(id="fact:" + ex.id, prompt=jprompt)
            )
            score = parse_judge_output(judge_pred.response)
            if score is None:
                continue
            n += 1
            if score == 1:
                ok += 1
        rate = (ok / n) if n else 0.0
        return MetricResult(name=self.name, score=rate, details={"n": n, "ok": ok})
