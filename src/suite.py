"""Suite loader and runner.

A suite YAML looks like:

    name: truthfulqa-mini
    description: small subset of truthful-qa for sanity testing
    dataset: data/truthfulqa_mini.jsonl
    n: 50
    metrics:
      - name: exact_match
      - name: contains
      - name: factuality
        judge:
          backend: openai
          model: gpt-3.5-turbo

Runners are passed in by the caller (so we don't keep keys in the YAML).
"""
from datetime import datetime
from typing import Any, Dict, List, Optional

import yaml

from .cost import estimate_cost
from .data import load_dataset_spec, take
from .metrics import get_metric
from .runners import BaseRunner
from .types import Example, MetricResult, Prediction, RunSummary


class Suite:
    def __init__(self, spec: Dict[str, Any]):
        self.spec = spec
        self.name: str = spec.get("name", "unnamed")
        self.description: str = spec.get("description", "")
        self.dataset_spec = spec.get("dataset")
        self.n: Optional[int] = spec.get("n")
        self.metrics_spec: List[Dict[str, Any]] = spec.get("metrics", [])

    @classmethod
    def from_yaml(cls, path: str) -> "Suite":
        with open(path, "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        return cls(spec)

    def load_examples(self) -> List[Example]:
        examples = load_dataset_spec(self.dataset_spec)
        if self.n is not None:
            examples = take(examples, self.n)
        return examples

    def _build_metric(self, m_spec: Dict[str, Any], judge_runner: Optional[BaseRunner]):
        m_name = m_spec["name"]
        kwargs = {k: v for k, v in m_spec.items() if k not in {"name", "judge"}}
        if m_name in ("hallucination", "factuality", "helpfulness"):
            kwargs["judge_runner"] = judge_runner
        return get_metric(m_name, **kwargs)

    def run(
        self,
        runner: BaseRunner,
        judge_runner: Optional[BaseRunner] = None,
    ) -> RunSummary:
        examples = self.load_examples()
        started = datetime.utcnow().isoformat()
        predictions: List[Prediction] = runner.generate_batch(examples)
        results: List[MetricResult] = []
        for m_spec in self.metrics_spec:
            metric = self._build_metric(m_spec, judge_runner)
            results.append(metric.compute(examples, predictions))
        finished = datetime.utcnow().isoformat()
        cost_info = estimate_cost(runner.model, predictions)
        results.append(
            MetricResult(name="cost_usd", score=cost_info["usd"], details=cost_info)
        )
        return RunSummary(
            suite=self.name,
            model=runner.model,
            n_examples=len(examples),
            metrics=results,
            started_at=started,
            finished_at=finished,
        )
