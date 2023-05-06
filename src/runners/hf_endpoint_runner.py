"""HuggingFace inference endpoint runner.

Hits a HF inference endpoint URL with the standard hosted-inference payload.
Works for free inference API or paid Inference Endpoints.
"""
import os
import time
from typing import Optional

import requests

from ..types import Example, Prediction
from .base import BaseRunner


class HFEndpointRunner(BaseRunner):
    name = "hf_endpoint"

    def __init__(
        self,
        model: str,
        endpoint: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        api_key_env: str = "HF_API_TOKEN",
        timeout_s: float = 60.0,
        **kwargs,
    ):
        super().__init__(model=model, **kwargs)
        if endpoint is None:
            endpoint = "https://api-inference.huggingface.co/models/" + model
        self.endpoint = endpoint
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s
        token = os.environ.get(api_key_env, "")
        self._headers = {"Authorization": "Bearer " + token} if token else {}

    def generate(self, example: Example) -> Prediction:
        payload = {
            "inputs": example.prompt,
            "parameters": {
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "return_full_text": False,
            },
        }
        t0 = time.time()
        r = requests.post(
            self.endpoint, json=payload, headers=self._headers, timeout=self.timeout_s
        )
        r.raise_for_status()
        dt = (time.time() - t0) * 1000.0
        body = r.json()
        # the inference API returns either a list of dicts with "generated_text" or a single dict
        if isinstance(body, list) and body:
            text = body[0].get("generated_text", "")
        elif isinstance(body, dict):
            text = body.get("generated_text", "")
        else:
            text = ""
        return Prediction(example_id=example.id, response=text, latency_ms=dt)
