"""LLM provider abstraction (optional — agents can be purely rule-based)."""
from .provider import LLM, MockLLM, OpenAILLM, default_llm

__all__ = ["LLM", "MockLLM", "OpenAILLM", "default_llm"]
