"""LLM-as-judge helpfulness metric. Score is the average rating in [1,5], rescaled to [0,1]."""
import re
from typing import List

from ..judge_prompts import HELPFULNESS_PROMPT
from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


_SCORE_RE = re.compile(r"SCORE\s*:\s*([1-5])", re.IGNORECASE)


class HelpfulnessJudge(BaseMetric):
    name = "helpfulness"

    def __init__(self, judge_runner=None, prompt_template: str = HELPFULNESS_PROMPT):
        self.judge_runner = judge_runner
        self.prompt_template = prompt_template

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        if self.judge_runner is None:
            raise RuntimeError("HelpfulnessJudge needs a judge_runner")
        pred_by_id = {p.example_id: p for p in predictions}
        scores = []
        for ex in examples:
            p = pred_by_id.get(ex.id)
            if p is None:
                continue
            jprompt = self.prompt_template.format(question=ex.prompt, response=p.response)
            judge_pred = self.judge_runner.generate(
                Example(id="help:" + ex.id, prompt=jprompt)
            )
            m = _SCORE_RE.search(judge_pred.response or "")
            if not m:
                continue
            scores.append(int(m.group(1)))
        if not scores:
            return MetricResult(name=self.name, score=0.0, details={"n": 0})
        avg = sum(scores) / len(scores)
        return MetricResult(
            name=self.name,
            score=(avg - 1) / 4.0,
            details={"n": len(scores), "avg_1_5": avg},
        )
