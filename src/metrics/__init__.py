from .base import BaseMetric
from .bleu import BLEU
from .contains import Contains
from .exact_match import ExactMatch
from .rouge import ROUGE

__all__ = ["BaseMetric", "ExactMatch", "Contains", "BLEU", "ROUGE"]


_REGISTRY = {
    "exact_match": ExactMatch,
    "contains": Contains,
    "bleu": BLEU,
    "rouge": ROUGE,
}


def get_metric(name: str, **kwargs) -> BaseMetric:
    if name not in _REGISTRY:
        raise KeyError("unknown metric: %s. known: %s" % (name, list(_REGISTRY)))
    return _REGISTRY[name](**kwargs)
