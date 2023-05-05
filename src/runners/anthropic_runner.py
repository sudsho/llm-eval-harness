"""Anthropic runner. Uses the older completions API (Human/Assistant prompt format)."""
import os
import time

from ..types import Example, Prediction
from .base import BaseRunner

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

HUMAN_PREFIX = "\n\nHuman: "
AI_PREFIX = "\n\nAssistant:"


class AnthropicRunner(BaseRunner):
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-1",
        max_tokens_to_sample: int = 512,
        temperature: float = 0.0,
        api_key_env: str = "ANTHROPIC_API_KEY",
        **kwargs,
    ):
        super().__init__(model=model, **kwargs)
        if anthropic is None:
            raise RuntimeError("anthropic not installed")
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError("set %s in env" % api_key_env)
        self._client = anthropic.Client(api_key)
        self.max_tokens_to_sample = max_tokens_to_sample
        self.temperature = temperature

    def _format_prompt(self, prompt: str) -> str:
        return HUMAN_PREFIX + prompt + AI_PREFIX

    def generate(self, example: Example) -> Prediction:
        t0 = time.time()
        resp = self._client.completion(
            prompt=self._format_prompt(example.prompt),
            stop_sequences=[anthropic.HUMAN_PROMPT],
            model=self.model,
            max_tokens_to_sample=self.max_tokens_to_sample,
            temperature=self.temperature,
        )
        dt = (time.time() - t0) * 1000.0
        return Prediction(
            example_id=example.id,
            response=resp["completion"].strip(),
            latency_ms=dt,
            raw={"stop_reason": resp.get("stop_reason")},
        )
