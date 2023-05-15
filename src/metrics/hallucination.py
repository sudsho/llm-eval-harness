"""LLM-as-judge hallucination metric.

We ask a judge model whether the candidate's response contains claims not
supported by the reference. Lower score is better.
"""
import re
from typing import List, Optional

from ..judge_prompts import HALLUCINATION_PROMPT
from ..types import Example, MetricResult, Prediction
from .base import BaseMetric


_SCORE_RE = re.compile(r"SCORE\s*:\s*([01])", re.IGNORECASE)
_REASON_RE = re.compile(r"REASON\s*:\s*(.*)", re.IGNORECASE)


def parse_judge_output(text: str) -> Optional[int]:
    m = _SCORE_RE.search(text or "")
    if not m:
        return None
    return int(m.group(1))


class HallucinationJudge(BaseMetric):
    name = "hallucination"

    def __init__(self, judge_runner=None, prompt_template: str = HALLUCINATION_PROMPT):
        self.judge_runner = judge_runner
        self.prompt_template = prompt_template

    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        if self.judge_runner is None:
            raise RuntimeError("HallucinationJudge needs a judge_runner")
        pred_by_id = {p.example_id: p for p in predictions}
        n = 0
        bad = 0
        details = []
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
                Example(id="judge:" + ex.id, prompt=jprompt)
            )
            score = parse_judge_output(judge_pred.response)
            if score is None:
                continue
            n += 1
            if score == 1:
                bad += 1
                m = _REASON_RE.search(judge_pred.response)
                details.append({"id": ex.id, "reason": (m.group(1).strip() if m else "")})
        rate = (bad / n) if n else 0.0
        return MetricResult(
            name=self.name, score=rate, details={"n": n, "hallucinated": bad, "samples": details[:10]}
        )
