"""OpenAI ChatCompletion runner. Targets the openai==0.27.x API."""
import os
import time
from typing import Optional

from ..types import Example, Prediction
from .base import BaseRunner

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None


class OpenAIRunner(BaseRunner):
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
        max_tokens: int = 512,
        system_prompt: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        **kwargs,
    ):
        super().__init__(model=model, **kwargs)
        if openai is None:
            raise RuntimeError("openai not installed")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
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

    def generate(self, example: Example) -> Prediction:
        t0 = time.time()
        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=self._build_messages(example.prompt),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        dt = (time.time() - t0) * 1000.0
        text = resp["choices"][0]["message"]["content"]
        return Prediction(
            example_id=example.id,
            response=text,
            latency_ms=dt,
            raw={"usage": resp.get("usage", {})},
        )
