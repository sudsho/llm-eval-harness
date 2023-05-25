"""Tests for the dataset loader."""
import json
import os
import tempfile

import pytest

from src.data import load_dataset_spec, take


def test_load_inline_list():
    rows = [
        {"id": "a", "prompt": "p1", "reference": "r1"},
        {"input": "p2", "answer": "r2", "extra": 7},
    ]
    out = load_dataset_spec(rows)
    assert len(out) == 2
    assert out[0].id == "a"
    assert out[0].prompt == "p1"
    assert out[0].reference == "r1"
    assert out[1].prompt == "p2"
    assert out[1].reference == "r2"
    assert out[1].meta["extra"] == 7


def test_load_jsonl_file():
    rows = [
        {"id": "x1", "prompt": "hi", "reference": "hello"},
        {"id": "x2", "prompt": "ping", "reference": "pong"},
    ]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        out = load_dataset_spec(path)
    assert [e.id for e in out] == ["x1", "x2"]


def test_take_truncates():
    rows = [{"prompt": str(i)} for i in range(10)]
    out = take(load_dataset_spec(rows), 3)
    assert len(out) == 3


def test_unknown_spec_raises():
    with pytest.raises(ValueError):
        load_dataset_spec(123)
