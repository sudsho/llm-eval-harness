"""Test suite YAML loading without hitting any real API."""
import os
import tempfile

import yaml

from src.suite import Suite


def test_suite_from_yaml_roundtrip():
    spec = {
        "name": "tiny",
        "description": "a 2-row suite",
        "dataset": [
            {"id": "1", "prompt": "p", "reference": "r"},
            {"id": "2", "prompt": "p2", "reference": "r2"},
        ],
        "n": 1,
        "metrics": [{"name": "exact_match"}, {"name": "contains"}],
    }
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(spec, f)
        suite = Suite.from_yaml(path)
    assert suite.name == "tiny"
    assert suite.n == 1
    assert len(suite.metrics_spec) == 2
    examples = suite.load_examples()
    assert len(examples) == 1  # truncated to n=1
    assert examples[0].id == "1"
