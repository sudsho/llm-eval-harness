from .base import BaseMetric
from .contains import Contains
from .exact_match import ExactMatch

__all__ = ["BaseMetric", "ExactMatch", "Contains"]


_REGISTRY = {
    "exact_match": ExactMatch,
    "contains": Contains,
}


def get_metric(name: str, **kwargs) -> BaseMetric:
    if name not in _REGISTRY:
        raise KeyError("unknown metric: %s. known: %s" % (name, list(_REGISTRY)))
    return _REGISTRY[name](**kwargs)
