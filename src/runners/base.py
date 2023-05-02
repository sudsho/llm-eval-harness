"""Abstract base class for model runners."""
from abc import ABC, abstractmethod
from typing import List

from ..types import Example, Prediction


class BaseRunner(ABC):
    """A runner takes an Example and returns a Prediction.

    Concrete subclasses talk to a specific backend (OpenAI, Anthropic,
    HuggingFace inference, a local model, etc.).
    """

    name: str = "base"

    def __init__(self, model: str, **kwargs):
        self.model = model
        self.kwargs = kwargs

    @abstractmethod
    def generate(self, example: Example) -> Prediction:
        ...

    def generate_batch(self, examples: List[Example]) -> List[Prediction]:
        # default to a serial loop. Subclasses can override with concurrency.
        out = []
        for ex in examples:
            out.append(self.generate(ex))
        return out

    def __repr__(self):
        return "%s(model=%r)" % (self.__class__.__name__, self.model)
