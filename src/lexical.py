"""Small deterministic lexical helpers.

Shared by the offline local judge, the relevance metric, and the rule-based
toxicity fallback so they all tokenize and score text the same way. No model
downloads, no network, no randomness.
"""
import re
import string
from typing import Set

# a tiny stopword list is enough to stop function words from dominating overlap
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in", "on",
    "for", "with", "as", "at", "by", "is", "are", "was", "were", "be", "been",
    "it", "its", "this", "that", "these", "those", "do", "does", "did", "not",
    "no", "yes", "you", "your", "they", "them", "he", "she", "we", "i", "me",
    "my", "our", "us", "so", "than", "from", "about", "into", "there", "here",
    "what", "which", "who", "how", "when", "where", "why", "will", "would",
    "can", "could", "should", "has", "have", "had",
}

_PUNCT = str.maketrans("", "", string.punctuation)


def tokenize(text: str, drop_stopwords: bool = True) -> Set[str]:
    """Lowercase, strip punctuation, split on whitespace, return a token set."""
    if not text:
        return set()
    text = text.lower().translate(_PUNCT)
    text = re.sub(r"\s+", " ", text).strip()
    toks = {t for t in text.split(" ") if t}
    if drop_stopwords:
        toks = {t for t in toks if t not in _STOPWORDS}
    return toks


def recall_overlap(reference: str, candidate: str) -> float:
    """Fraction of reference content tokens that appear in the candidate."""
    ref = tokenize(reference)
    cand = tokenize(candidate)
    if not ref:
        return 0.0
    return len(ref & cand) / len(ref)


def precision_overlap(reference: str, candidate: str) -> float:
    """Fraction of candidate content tokens that are supported by the reference."""
    ref = tokenize(reference)
    cand = tokenize(candidate)
    if not cand:
        return 0.0
    return len(ref & cand) / len(cand)
