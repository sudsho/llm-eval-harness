from .anthropic_runner import AnthropicRunner
from .base import BaseRunner
from .hf_endpoint_runner import HFEndpointRunner
from .openai_runner import OpenAIRunner

__all__ = [
    "BaseRunner",
    "OpenAIRunner",
    "AnthropicRunner",
    "HFEndpointRunner",
    "LocalHFRunner",
]


def get_runner(name: str, **kwargs) -> BaseRunner:
    if name == "openai":
        return OpenAIRunner(**kwargs)
    if name == "anthropic":
        return AnthropicRunner(**kwargs)
    if name in ("hf_endpoint", "huggingface_endpoint"):
        return HFEndpointRunner(**kwargs)
    if name in ("local", "local_hf"):
        # lazy import so transformers/torch only loaded when needed
        from .local_runner import LocalHFRunner
        return LocalHFRunner(**kwargs)
    raise KeyError("unknown runner: %s" % name)
