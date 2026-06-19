"""LLM provider abstraction.

The framework does not require an LLM — agents can be purely rule-based. But many
autonomous agents use a language model for the THINK phase. This module gives you
a thin interface plus two implementations:

* :class:`MockLLM`     — deterministic, offline, zero-dependency. Used in tests
                         and the runnable example so the repo works out of the box.
* :class:`OpenAILLM`   — real provider, used only if you set OPENAI_API_KEY and
                         install the optional ``openai`` dependency.
"""
from __future__ import annotations

import os
from typing import List, Optional, Protocol


class LLM(Protocol):
    """Minimal chat interface every provider must satisfy."""

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        ...


class MockLLM:
    """Offline, deterministic stand-in for a real model.

    It returns canned 'facts' so the example research agent can run with no API
    key and no network. Swap in :class:`OpenAILLM` for real behaviour.
    """

    def __init__(self, canned: Optional[List[str]] = None) -> None:
        self._canned = canned or [
            "The Earth orbits the Sun once every 365.25 days.",
            "Water boils at 100 degrees Celsius at sea level.",
            "The speed of light in vacuum is about 299,792 km/s.",
            "Honey never spoils if stored sealed and dry.",
            "Octopuses have three hearts.",
        ]
        self._i = 0

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        fact = self._canned[self._i % len(self._canned)]
        self._i += 1
        return fact


class OpenAILLM:
    """Real OpenAI-backed provider. Requires the ``openai`` package + API key."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        try:
            from openai import OpenAI  # noqa: WPS433 - optional dependency
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Install the optional dependency to use OpenAILLM: pip install openai"
            ) from exc
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set the OPENAI_API_KEY environment variable.")
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def complete(self, prompt: str, system: Optional[str] = None) -> str:  # pragma: no cover
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=self._model, messages=messages, temperature=0.7
        )
        return resp.choices[0].message.content or ""


def default_llm() -> LLM:
    """Return OpenAILLM if credentials/lib are present, else the MockLLM."""
    if os.getenv("OPENAI_API_KEY"):
        try:
            return OpenAILLM()
        except Exception:  # noqa: BLE001 - fall back gracefully
            pass
    return MockLLM()
