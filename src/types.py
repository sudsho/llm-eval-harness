"""Common dataclasses used across runners and metrics."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Example:
    # one row of an eval dataset
    id: str
    prompt: str
    reference: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    example_id: str
    response: str
    latency_ms: float = 0.0
    raw: Optional[Dict[str, Any]] = None


@dataclass
class MetricResult:
    name: str
    score: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunSummary:
    suite: str
    model: str
    n_examples: int
    metrics: List[MetricResult]
    started_at: str = ""
    finished_at: str = ""
