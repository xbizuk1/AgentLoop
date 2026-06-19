"""The autonomous agent loop engine.

This is the core of the project. ``AgentLoop.run()`` drives the canonical cycle:

    PERCEIVE -> THINK -> ACT -> EVALUATE -> (exit?) -> repeat

It is deliberately framework-agnostic: it knows nothing about LLMs, HTTP, or any
specific task. You plug in an ``Agent`` (which supplies the think/act/evaluate
logic) and a set of exit conditions, and the engine handles the orchestration,
iteration counting, error capture and termination.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from .exit_conditions import ExitCondition, first_match, max_iterations
from .state import Action, AgentState

logger = logging.getLogger("agentloop")


class Agent:
    """Base class defining the agent's policy for one iteration of the loop.

    Subclass and override the three phases. The engine calls them in order each
    iteration and persists their effects on ``state``.
    """

    def perceive(self, state: AgentState) -> None:
        """Gather/refresh any context the agent needs before deciding. Optional."""

    def think(self, state: AgentState) -> Optional[Action]:
        """Decide the next Action to take. Return ``None`` to take no action.

        Must return an :class:`Action` describing which tool to call and with
        what arguments, or ``None`` (e.g. when the agent believes it is done).
        """
        raise NotImplementedError

    def act(self, state: AgentState, action: Action) -> Action:
        """Execute the chosen action. Override if you need custom dispatch.

        The default implementation expects the subclass to expose a
        ``tools`` ToolRegistry attribute and calls the named tool on it.
        """
        tools = getattr(self, "tools", None)
        if tools is None:
            raise NotImplementedError(
                "Default act() requires a `tools` ToolRegistry. "
                "Either set self.tools or override act()."
            )
        try:
            action.result = tools.call(action.tool, **action.args)
        except Exception as exc:  # noqa: BLE001 - capture, never crash the loop
            action.error = f"{type(exc).__name__}: {exc}"
        return action

    def evaluate(self, state: AgentState) -> None:
        """Inspect the latest action's result and update progress. Optional.

        Typical work here: parse the tool output, store useful bits in the
        scratchpad, and set ``state.result`` once the goal looks satisfied.
        """


class AgentLoop:
    """Orchestrates an :class:`Agent` until an exit condition is satisfied."""

    def __init__(
        self,
        agent: Agent,
        exit_conditions: Optional[List[ExitCondition]] = None,
        hard_max_iterations: int = 50,
    ) -> None:
        """Create a loop.

        Args:
            agent: The policy object supplying think/act/evaluate.
            exit_conditions: Conditions checked after every iteration. The loop
                stops on the first that trips. A ``max_iterations`` safety cap is
                always appended automatically.
            hard_max_iterations: Absolute upper bound, even if no other condition
                is supplied. Prevents infinite loops by construction.
        """
        self.agent = agent
        conditions = list(exit_conditions or [])
        # Always guarantee a hard stop so the loop can never run forever.
        conditions.append(max_iterations(hard_max_iterations))
        self._exit = first_match(conditions)

    def run(self, goal: str, **initial_scratchpad) -> AgentState:
        """Run the loop until an exit condition is met; return the final state."""
        state = AgentState(goal=goal, scratchpad=dict(initial_scratchpad))
        logger.info("Starting loop. Goal: %s", goal)

        while not state.finished:
            state.iteration += 1
            logger.info("--- iteration %d ---", state.iteration)

            # PERCEIVE
            self.agent.perceive(state)

            # THINK
            action = self.agent.think(state)

            # ACT (only if the agent decided to do something)
            if action is not None:
                action = self.agent.act(state, action)
                state.record(action)
                if action.error:
                    logger.warning("Action %s failed: %s", action.tool, action.error)
                else:
                    logger.info("Action %s -> %r", action.tool, action.result)

            # EVALUATE
            self.agent.evaluate(state)

            # EXIT? — check all conditions
            reason = self._exit(state)
            if reason:
                state.finished = True
                state.exit_reason = reason
                logger.info("Loop finished: %s", reason)

        return state
