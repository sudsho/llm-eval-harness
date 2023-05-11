"""Dataset loading helpers.

Supports a few sources:
  - inline JSONL file (path)
  - HuggingFace datasets (hf://name[:split])
  - inline list (used in tests)
"""
import json
import os
from typing import Any, Dict, Iterable, List

from .types import Example


def _from_jsonl(path: str) -> List[Example]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out.append(_row_to_example(row, default_id=str(i)))
    return out


def _row_to_example(row: Dict[str, Any], default_id: str = "") -> Example:
    ex_id = str(row.get("id", default_id))
    prompt = row.get("prompt") or row.get("input") or row.get("question") or ""
    reference = row.get("reference") or row.get("answer") or row.get("target")
    meta = {k: v for k, v in row.items() if k not in {"id", "prompt", "input", "question", "reference", "answer", "target"}}
    return Example(id=ex_id, prompt=prompt, reference=reference, meta=meta)


def _from_hf(spec: str) -> List[Example]:
    # spec is "hf://name[:split]" or "name[:split]"
    if spec.startswith("hf://"):
        spec = spec[len("hf://"):]
    if ":" in spec:
        name, split = spec.split(":", 1)
    else:
        name, split = spec, "validation"
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError("datasets not installed: %s" % e)
    ds = load_dataset(name, split=split)
    out = []
    for i, row in enumerate(ds):
        out.append(_row_to_example(dict(row), default_id="%s-%d" % (name, i)))
    return out


def load_dataset_spec(spec: Any) -> List[Example]:
    """Resolve a dataset spec into a list of Examples.

    A spec is either:
      - a string path to a .jsonl file
      - a string starting with hf:// or matching "<name>[:<split>]"
      - a list of dicts (will be converted directly)
    """
    if isinstance(spec, list):
        return [_row_to_example(r, default_id=str(i)) for i, r in enumerate(spec)]
    if isinstance(spec, str):
        if spec.endswith(".jsonl") and os.path.exists(spec):
            return _from_jsonl(spec)
        if spec.startswith("hf://") or "/" in spec:
            return _from_hf(spec)
        if os.path.exists(spec):
            return _from_jsonl(spec)
    raise ValueError("could not load dataset spec: %r" % (spec,))


def take(examples: Iterable[Example], n: int) -> List[Example]:
    out = []
    for i, e in enumerate(examples):
        if i >= n:
            break
        out.append(e)
    return out
