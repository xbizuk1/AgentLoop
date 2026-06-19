"""agentloop — a minimal, framework-agnostic engine for autonomous agent loops.

Repeatable, goal-driven workflows that run until an exit condition is met.
"""
from .core.loop import Agent, AgentLoop
from .core.state import Action, AgentState
from .core import exit_conditions
from .tools.registry import Tool, ToolRegistry

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentLoop",
    "AgentState",
    "Action",
    "exit_conditions",
    "Tool",
    "ToolRegistry",
]
