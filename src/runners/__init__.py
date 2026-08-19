from .anthropic_runner import AnthropicRunner
from .base import BaseRunner
from .hf_endpoint_runner import HFEndpointRunner
from .local_judge_runner import LocalJudgeRunner
from .mock_runner import MockRunner
from .openai_runner import OpenAIRunner

__all__ = [
    "BaseRunner",
    "OpenAIRunner",
    "AnthropicRunner",
    "HFEndpointRunner",
    "LocalHFRunner",
    "MockRunner",
    "LocalJudgeRunner",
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
    if name == "mock":
        return MockRunner(**kwargs)
    if name in ("localjudge", "local_judge"):
        return LocalJudgeRunner(**kwargs)
    raise KeyError("unknown runner: %s" % name)
