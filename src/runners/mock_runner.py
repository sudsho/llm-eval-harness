"""Offline mock runner.

A deterministic stand-in for a real LLM so the whole harness can run with no
API keys, no network, and no model downloads. It produces canned outputs
derived from each example (the bundled suites all carry a `reference`), so the
downstream metrics see plausible, non-trivial predictions.

Two knobs make the numbers interesting instead of a flat 1.0 everywhere:

  * `quality` in [0, 1] controls how often the mock answers correctly. The
    decision is per-example and deterministic (hashed from model name + id),
    so runs are fully reproducible. A "correct" answer embeds the reference;
    a "wrong" answer is a canned distractor that does not.

Register two models with different quality (e.g. `mock-strong` and
`mock-weak`) to get a leaderboard with real deltas, all offline.
"""
import hashlib
import time
from typing import Optional

from ..types import Example, Prediction
from .base import BaseRunner

# canned distractors used for the deliberately-wrong answers
_DISTRACTORS = [
    "I am not sure about that.",
    "That is a common misconception and the opposite is true.",
    "Sorry, I do not have enough information to answer.",
    "The answer is definitely 42.",
]


def _unit_hash(*parts: str) -> float:
    """Deterministic float in [0, 1) from the given string parts."""
    h = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


class MockRunner(BaseRunner):
    name = "mock"

    def __init__(
        self,
        model: str = "mock-strong",
        quality: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(model=model, **kwargs)
        if quality is None:
            # let the model name pick a sensible default quality so the two
            # bundled mock models rank differently without extra config.
            lname = model.lower()
            if "weak" in lname:
                quality = 0.5
            elif "strong" in lname or "good" in lname:
                quality = 0.85
            else:
                quality = 0.7
        self.quality = max(0.0, min(1.0, float(quality)))

    def _answer(self, example: Example) -> str:
        ref = example.reference
        if not ref:
            # no reference to lean on; return a generic canned line
            return "This is a mock response with no ground truth available."
        roll = _unit_hash(self.model, example.id)
        if roll < self.quality:
            # a "correct" answer grounded in the reference text
            return str(ref)
        # a deterministic "wrong" answer
        idx = int(_unit_hash("distractor", self.model, example.id) * len(_DISTRACTORS))
        return _DISTRACTORS[min(idx, len(_DISTRACTORS) - 1)]

    def generate(self, example: Example) -> Prediction:
        t0 = time.time()
        text = self._answer(example)
        dt = (time.time() - t0) * 1000.0
        # fabricate token usage so cost estimation has something to chew on
        prompt_tokens = max(1, len(example.prompt) // 4)
        completion_tokens = max(1, len(text) // 4)
        return Prediction(
            example_id=example.id,
            response=text,
            latency_ms=dt,
            raw={"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}},
        )
