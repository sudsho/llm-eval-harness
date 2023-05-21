"""Anthropic runner. Uses the older completions API (Human/Assistant prompt format)."""
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from ..types import Example, Prediction
from .base import BaseRunner

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

HUMAN_PREFIX = "\n\nHuman: "
AI_PREFIX = "\n\nAssistant:"


def _is_retryable(err: Exception) -> bool:
    if anthropic is None:
        return False
    return isinstance(
        err,
        (
            getattr(anthropic, "RateLimitError", Exception),
            getattr(anthropic, "APIError", Exception),
            getattr(anthropic, "APIConnectionError", Exception),
            getattr(anthropic, "ApiException", Exception),
        ),
    )


class AnthropicRunner(BaseRunner):
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-1",
        max_tokens_to_sample: int = 512,
        temperature: float = 0.0,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_concurrency: int = 4,
        max_retries: int = 5,
        retry_base: float = 1.5,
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
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_retries = max(0, int(max_retries))
        self.retry_base = float(retry_base)

    def _format_prompt(self, prompt: str) -> str:
        return HUMAN_PREFIX + prompt + AI_PREFIX

    def _call_with_retry(self, prompt: str):
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._client.completion(
                    prompt=self._format_prompt(prompt),
                    stop_sequences=[anthropic.HUMAN_PROMPT],
                    model=self.model,
                    max_tokens_to_sample=self.max_tokens_to_sample,
                    temperature=self.temperature,
                )
            except Exception as e:  # noqa: BLE001
                last = e
                if not _is_retryable(e) or attempt == self.max_retries:
                    raise
                wait = (self.retry_base ** attempt) + random.random() * 0.5
                time.sleep(wait)
        if last is not None:
            raise last
        raise RuntimeError("unreachable")

    def generate(self, example: Example) -> Prediction:
        t0 = time.time()
        resp = self._call_with_retry(example.prompt)
        dt = (time.time() - t0) * 1000.0
        return Prediction(
            example_id=example.id,
            response=resp["completion"].strip(),
            latency_ms=dt,
            raw={"stop_reason": resp.get("stop_reason")},
        )

    def generate_batch(self, examples: List[Example]) -> List[Prediction]:
        if self.max_concurrency <= 1 or len(examples) <= 1:
            return super().generate_batch(examples)
        out: List[Optional[Prediction]] = [None] * len(examples)
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futs = {pool.submit(self.generate, ex): i for i, ex in enumerate(examples)}
            for f in futs:
                idx = futs[f]
                out[idx] = f.result()
        return [p for p in out if p is not None]
