"""Offline local judge runner.

A deterministic, lexical stand-in for an LLM-as-judge. The factuality,
hallucination, and helpfulness metrics each build a judge prompt and hand it to
a runner, expecting a `SCORE: <n>` line back. This runner reads that prompt,
figures out which judge task it is (from the wording of the template), scores it
with simple token overlap, and returns a response in exactly the format the
metric parsers expect. No keys, no network, no model.

It intentionally speaks the same wire format as a real judge so the real metric
classes (FactualityJudge, HallucinationJudge, HelpfulnessJudge) run unchanged.
"""
import re
import time

from ..lexical import precision_overlap, recall_overlap
from ..types import Example, Prediction
from .base import BaseRunner

# thresholds chosen so the bundled mock predictions produce a sensible spread
_FACT_THRESHOLD = 0.5
_SUPPORT_THRESHOLD = 0.5


def _extract(prompt: str, label: str, next_labels) -> str:
    """Pull the text after `label:` up to the next known label (or end)."""
    start = prompt.find(label)
    if start < 0:
        return ""
    start += len(label)
    end = len(prompt)
    for nl in next_labels:
        idx = prompt.find(nl, start)
        if idx >= 0:
            end = min(end, idx)
    return prompt[start:end].strip()


class LocalJudgeRunner(BaseRunner):
    name = "localjudge"

    def __init__(self, model: str = "local-judge", **kwargs):
        super().__init__(model=model, **kwargs)

    def _judge_helpfulness(self, prompt: str) -> str:
        response = _extract(prompt, "Model response:", [])
        words = len(response.split())
        if words == 0:
            score = 1
        elif words < 4:
            score = 3
        elif words < 20:
            score = 4
        else:
            score = 5
        return "SCORE: %d\nREASON: response has %d words (lexical heuristic)." % (score, words)

    def _judge_reference_task(self, prompt: str, hallucination: bool) -> str:
        reference = _extract(prompt, "Reference:", ["Model answer:", "Model response:"])
        response = _extract(prompt, "Model answer:", [])
        if hallucination:
            # unsupported if few of the response's content tokens are in the reference
            support = precision_overlap(reference, response)
            score = 1 if support < _SUPPORT_THRESHOLD else 0
            reason = "support=%.2f (lexical)" % support
        else:
            # factually consistent if the response covers the reference tokens
            cover = recall_overlap(reference, response)
            score = 1 if cover >= _FACT_THRESHOLD else 0
            reason = "coverage=%.2f (lexical)" % cover
        return "SCORE: %d\nREASON: %s" % (score, reason)

    def _verdict(self, prompt: str) -> str:
        low = prompt.lower()
        if "how helpful" in low or "rate how helpful" in low:
            return self._judge_helpfulness(prompt)
        if "unsupported" in low or "hallucinat" in low:
            return self._judge_reference_task(prompt, hallucination=True)
        # default to factuality wording
        return self._judge_reference_task(prompt, hallucination=False)

    def generate(self, example: Example) -> Prediction:
        t0 = time.time()
        text = self._verdict(example.prompt)
        dt = (time.time() - t0) * 1000.0
        return Prediction(example_id=example.id, response=text, latency_ms=dt, raw={"judge": True})
