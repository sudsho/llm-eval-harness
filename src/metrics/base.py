"""Abstract base class for metrics."""
from abc import ABC, abstractmethod
from typing import List

from ..types import Example, MetricResult, Prediction


class BaseMetric(ABC):
    """Compute a score given (examples, predictions).

    Subclasses can be reference-based (need example.reference), pure
    response-based (toxicity), or LLM-as-judge.
    """

    name: str = "base"

    @abstractmethod
    def compute(self, examples: List[Example], predictions: List[Prediction]) -> MetricResult:
        ...
