"""Exit conditions — the rules that decide when an autonomous loop should stop.

An ExitCondition is any callable that receives the current AgentState and returns
either ``None`` (keep going) or a string describing why the loop should stop.

Combine several conditions; the loop stops as soon as ANY of them trips. This is
what makes the loop *self-terminating* instead of running forever.
"""
from __future__ import annotations

from typing import Callable, List, Optional

from .state import AgentState

# An exit condition: state -> reason-to-stop (str) | None (continue)
ExitCondition = Callable[[AgentState], Optional[str]]


def max_iterations(limit: int) -> ExitCondition:
    """Stop after ``limit`` iterations. A mandatory safety net for every loop."""

    def _cond(state: AgentState) -> Optional[str]:
        if state.iteration >= limit:
            return f"Reached max iterations ({limit})"
        return None

    return _cond


def time_budget(seconds: float) -> ExitCondition:
    """Stop once the loop has run longer than ``seconds``."""

    def _cond(state: AgentState) -> Optional[str]:
        if state.elapsed >= seconds:
            return f"Exceeded time budget ({seconds}s)"
        return None

    return _cond


def no_progress(max_consecutive_failures: int = 3) -> ExitCondition:
    """Stop if the agent fails repeatedly with no successful action in between."""

    def _cond(state: AgentState) -> Optional[str]:
        fails = state.consecutive_failures()
        if fails >= max_consecutive_failures:
            return f"No progress: {fails} consecutive failures"
        return None

    return _cond


def goal_satisfied(predicate: Callable[[AgentState], bool],
                   label: str = "Goal satisfied") -> ExitCondition:
    """Stop when a custom predicate over the state returns True.

    This is the *success* exit — supply the logic that defines "done" for your
    specific goal (e.g. enough facts collected, ticket resolved, target found).
    """

    def _cond(state: AgentState) -> Optional[str]:
        if predicate(state):
            return label
        return None

    return _cond


def first_match(conditions: List[ExitCondition]) -> ExitCondition:
    """Combine many conditions into one; trips on the first that matches."""

    def _cond(state: AgentState) -> Optional[str]:
        for condition in conditions:
            reason = condition(state)
            if reason:
                return reason
        return None

    return _cond
