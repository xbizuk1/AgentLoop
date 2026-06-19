"""Research agent — the shipped example of an autonomous, goal-driven loop.

Goal: collect at least ``target_facts`` verified facts about a topic.

Each iteration the agent:
  1. THINK  -> asks the LLM for one new candidate fact.
  2. ACT    -> runs the `verify_fact` tool (a cheap heuristic / could be a search).
  3. EVALUATE -> if verified and not a duplicate, stores it in the scratchpad.

The loop self-terminates when enough verified facts are gathered (success), or
when the safety nets trip (max iterations / time budget / repeated failures).
"""
from __future__ import annotations

from typing import Optional

from ..core.loop import Agent
from ..core.state import Action, AgentState
from ..llm.provider import LLM, default_llm
from ..tools.registry import ToolRegistry


def build_tools() -> ToolRegistry:
    """Construct the tool registry available to the research agent."""
    registry = ToolRegistry()

    @registry.register("verify_fact", "Verify a candidate fact; returns bool + reason")
    def verify_fact(fact: str) -> dict:
        # In a real system this could hit a search API or a knowledge base.
        # Here we use a simple, deterministic heuristic: a fact is 'verified'
        # if it is a non-trivial, well-formed sentence ending in a period.
        text = (fact or "").strip()
        ok = len(text) > 15 and text.endswith(".")
        return {"verified": ok, "reason": "well-formed" if ok else "too short / malformed"}

    return registry


class ResearchAgent(Agent):
    """Gathers verified facts about a topic until the target count is reached."""

    def __init__(self, llm: Optional[LLM] = None, target_facts: int = 3) -> None:
        self.llm = llm or default_llm()
        self.tools = build_tools()
        self.target_facts = target_facts

    def think(self, state: AgentState) -> Optional[Action]:
        topic = state.scratchpad.get("topic", state.goal)
        known = state.scratchpad.setdefault("facts", [])
        prompt = (
            f"Provide ONE concise, true fact about: {topic}. "
            f"Do not repeat any of these:\n" + "\n".join(known)
        )
        candidate = self.llm.complete(prompt, system="You are a precise research assistant.")
        return Action(tool="verify_fact", args={"fact": candidate})

    def evaluate(self, state: AgentState) -> None:
        action = state.last_action()
        if not action or not action.succeeded:
            return
        candidate = action.args["fact"].strip()
        verified = action.result.get("verified")
        facts = state.scratchpad.setdefault("facts", [])
        if verified and candidate not in facts:
            facts.append(candidate)
        # Publish a result once we hit the target.
        if len(facts) >= self.target_facts:
            state.result = {
                "topic": state.scratchpad.get("topic", state.goal),
                "facts": facts[: self.target_facts],
            }

    # Convenience predicate used to build the success exit condition.
    def is_done(self, state: AgentState) -> bool:
        return len(state.scratchpad.get("facts", [])) >= self.target_facts
