"""Agent state management.

The state object is the agent's memory. It is passed through every iteration of
the loop and accumulates everything the agent has perceived, decided and done.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Action:
    """A single tool invocation the agent decided to take in one iteration."""

    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: Optional[str] = None
    iteration: int = 0

    @property
    def succeeded(self) -> bool:
        return self.error is None


@dataclass
class AgentState:
    """Mutable memory carried across every loop iteration.

    Attributes:
        goal:        Natural-language description of what success looks like.
        iteration:   Current loop iteration (0-indexed, incremented each cycle).
        started_at:  Monotonic timestamp when the loop started.
        scratchpad:  Free-form key/value store the agent uses to track progress.
        history:     Ordered log of every Action the agent has taken.
        finished:    Set True once an exit condition is satisfied.
        result:      The final payload produced when the goal is reached.
        exit_reason: Human-readable explanation of *why* the loop stopped.
    """

    goal: str
    iteration: int = 0
    started_at: float = field(default_factory=time.monotonic)
    scratchpad: Dict[str, Any] = field(default_factory=dict)
    history: List[Action] = field(default_factory=list)
    finished: bool = False
    result: Any = None
    exit_reason: Optional[str] = None

    # ---- convenience helpers ------------------------------------------------
    @property
    def elapsed(self) -> float:
        """Seconds elapsed since the loop began."""
        return time.monotonic() - self.started_at

    def record(self, action: Action) -> None:
        """Append an executed action to the history log."""
        action.iteration = self.iteration
        self.history.append(action)

    def last_action(self) -> Optional[Action]:
        return self.history[-1] if self.history else None

    def consecutive_failures(self) -> int:
        """How many of the most recent actions failed in a row."""
        count = 0
        for action in reversed(self.history):
            if action.succeeded:
                break
            count += 1
        return count

    def summary(self) -> Dict[str, Any]:
        """A compact, serialisable snapshot useful for logging or reporting."""
        return {
            "goal": self.goal,
            "iterations": self.iteration,
            "elapsed_seconds": round(self.elapsed, 3),
            "actions_taken": len(self.history),
            "finished": self.finished,
            "exit_reason": self.exit_reason,
            "result": self.result,
        }
