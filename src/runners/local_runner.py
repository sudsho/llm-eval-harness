"""Local HuggingFace transformers runner. Loads a model in-process.

Mostly useful for small open models (<= 7B) on a single GPU/CPU.
"""
import time
from typing import Optional

from ..types import Example, Prediction
from .base import BaseRunner


class LocalHFRunner(BaseRunner):
    name = "local"

    def __init__(
        self,
        model: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        device: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(model=model, **kwargs)
        # imports are lazy because transformers is a heavy dep
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model_obj = AutoModelForCausalLM.from_pretrained(model)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_obj.to(device)
        self.model_obj.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def generate(self, example: Example) -> Prediction:
        inputs = self.tokenizer(example.prompt, return_tensors="pt").to(self.device)
        t0 = time.time()
        with self._torch.no_grad():
            out = self.model_obj.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-6),
            )
        dt = (time.time() - t0) * 1000.0
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return Prediction(example_id=example.id, response=text, latency_ms=dt)
