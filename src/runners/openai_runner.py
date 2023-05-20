"""OpenAI ChatCompletion runner. Targets the openai==0.27.x API."""
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from ..types import Example, Prediction
from .base import BaseRunner

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None


# Errors we are willing to retry on. Things like InvalidRequest are intentionally
# left out so we don't burn tokens on a hopeless prompt.
def _is_retryable(err: Exception) -> bool:
    if openai is None:
        return False
    return isinstance(
        err,
        (
            getattr(openai.error, "RateLimitError", Exception),
            getattr(openai.error, "APIError", Exception),
            getattr(openai.error, "APIConnectionError", Exception),
            getattr(openai.error, "Timeout", Exception),
            getattr(openai.error, "ServiceUnavailableError", Exception),
        ),
    )


class OpenAIRunner(BaseRunner):
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
        max_tokens: int = 512,
        system_prompt: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_concurrency: int = 4,
        max_retries: int = 5,
        retry_base: float = 1.5,
        **kwargs,
    ):
        super().__init__(model=model, **kwargs)
        if openai is None:
            raise RuntimeError("openai not installed")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_retries = max(0, int(max_retries))
        self.retry_base = float(retry_base)
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError("set %s in env" % api_key_env)
        openai.api_key = api_key

    def _build_messages(self, prompt: str):
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": prompt})
        return msgs

    def _call_with_retry(self, prompt: str):
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                return openai.ChatCompletion.create(
                    model=self.model,
                    messages=self._build_messages(prompt),
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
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
        text = resp["choices"][0]["message"]["content"]
        return Prediction(
            example_id=example.id,
            response=text,
            latency_ms=dt,
            raw={"usage": resp.get("usage", {})},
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
