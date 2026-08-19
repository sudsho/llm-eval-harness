from .base import BaseMetric
from .bleu import BLEU
from .contains import Contains
from .custom import CustomMetric
from .exact_match import ExactMatch
from .factuality import FactualityJudge
from .hallucination import HallucinationJudge
from .helpfulness import HelpfulnessJudge
from .relevance import Relevance
from .rouge import ROUGE
from .toxicity import Toxicity

__all__ = [
    "BaseMetric",
    "ExactMatch",
    "Contains",
    "BLEU",
    "ROUGE",
    "Toxicity",
    "Relevance",
    "HallucinationJudge",
    "FactualityJudge",
    "HelpfulnessJudge",
    "CustomMetric",
]


_REGISTRY = {
    "exact_match": ExactMatch,
    "contains": Contains,
    "bleu": BLEU,
    "rouge": ROUGE,
    "toxicity": Toxicity,
    "relevance": Relevance,
    "hallucination": HallucinationJudge,
    "factuality": FactualityJudge,
    "helpfulness": HelpfulnessJudge,
    "custom": CustomMetric,
}


def get_metric(name: str, **kwargs) -> BaseMetric:
    if name not in _REGISTRY:
        raise KeyError("unknown metric: %s. known: %s" % (name, list(_REGISTRY)))
    return _REGISTRY[name](**kwargs)
