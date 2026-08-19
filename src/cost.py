"""Rough USD cost estimation per run.

Numbers are based on public pricing as of mid-2023. They can drift, so consider
this a directional estimate, not an invoice. Override via env or by passing a
custom dict to estimate_cost().
"""
from typing import Dict, Iterable, Optional

from .types import Prediction

# (input_per_1k, output_per_1k) in USD
PRICE_TABLE_USD: Dict[str, Dict[str, float]] = {
    "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
    "gpt-3.5-turbo-16k": {"input": 0.003, "output": 0.004},
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-4-32k": {"input": 0.06, "output": 0.12},
    "claude-1": {"input": 0.01102, "output": 0.03268},
    "claude-instant-1": {"input": 0.00163, "output": 0.00551},
    # nominal pricing for the offline mock runner so cost_usd is non-zero in
    # smoke runs. Prefix-matches mock-strong / mock-weak / mock-*.
    "mock": {"input": 0.0005, "output": 0.001},
}


def _lookup(model: str, table: Dict[str, Dict[str, float]]) -> Optional[Dict[str, float]]:
    if model in table:
        return table[model]
    # try a prefix match for date-suffixed names like gpt-4-0613
    for key in table:
        if model.startswith(key):
            return table[key]
    return None


def estimate_cost(
    model: str,
    predictions: Iterable[Prediction],
    table: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """Return a small dict {input_tokens, output_tokens, usd}.

    Skips silently if the model isn't in the price table. Reads token counts
    from each prediction's `raw['usage']` (OpenAI shape). Anthropic doesn't
    return token counts the same way; in that case we fall back to a crude
    chars/4 heuristic.
    """
    table = table or PRICE_TABLE_USD
    rates = _lookup(model, table)
    in_tok = 0
    out_tok = 0
    for p in predictions:
        usage = (p.raw or {}).get("usage") if isinstance(p.raw, dict) else None
        if usage and "prompt_tokens" in usage:
            in_tok += int(usage.get("prompt_tokens", 0))
            out_tok += int(usage.get("completion_tokens", 0))
        else:
            out_tok += max(1, len(p.response) // 4)
    if not rates:
        return {"input_tokens": float(in_tok), "output_tokens": float(out_tok), "usd": 0.0}
    usd = (in_tok / 1000.0) * rates["input"] + (out_tok / 1000.0) * rates["output"]
    return {
        "input_tokens": float(in_tok),
        "output_tokens": float(out_tok),
        "usd": round(usd, 6),
    }
