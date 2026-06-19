"""Tool registry — the capabilities an agent can invoke during the ACT phase.

Tools are plain Python functions registered by name. The agent's policy decides
*which* tool to call and *with what arguments*; the registry handles dispatch and
error capture so a failing tool never crashes the loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass
class Tool:
    name: str
    func: Callable[..., Any]
    description: str = ""


class ToolRegistry:
    """Holds named tools and dispatches calls to them safely."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, name: str, description: str = ""):
        """Decorator to register a function as a named tool.

        Example::

            registry = ToolRegistry()

            @registry.register("add", "Add two numbers")
            def add(a, b):
                return a + b
        """

        def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._tools[name] = Tool(name=name, func=func, description=description)
            return func

        return _decorator

    def add(self, name: str, func: Callable[..., Any], description: str = "") -> None:
        """Imperatively register a tool (alternative to the decorator)."""
        self._tools[name] = Tool(name=name, func=func, description=description)

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        """Human-readable catalogue of available tools (handy for LLM prompts)."""
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())

    def call(self, name: str, **kwargs) -> Any:
        """Invoke a tool by name. Raises KeyError if the tool is unknown."""
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}. Available: {self.names()}")
        return self._tools[name].func(**kwargs)
