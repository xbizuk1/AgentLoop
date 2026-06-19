"""Tests for the core loop engine and exit conditions."""
from agentloop import AgentLoop, Agent
from agentloop.core import exit_conditions as ec
from agentloop.core.state import Action, AgentState
from agentloop.agents import ResearchAgent
from agentloop.llm import MockLLM


def test_max_iterations_is_always_enforced():
    """Even an agent that never finishes must stop at the hard cap."""

    class ForeverAgent(Agent):
        def think(self, state):
            return None  # never makes progress

    loop = AgentLoop(ForeverAgent(), hard_max_iterations=5)
    state = loop.run("never ending goal")
    assert state.finished
    assert state.iteration == 5
    assert "max iterations" in state.exit_reason.lower()


def test_goal_satisfied_exit():
    """Loop stops as soon as the success predicate is true."""

    class CounterAgent(Agent):
        def think(self, state):
            state.scratchpad["n"] = state.scratchpad.get("n", 0) + 1
            return None

    loop = AgentLoop(
        CounterAgent(),
        exit_conditions=[ec.goal_satisfied(lambda s: s.scratchpad.get("n", 0) >= 3)],
        hard_max_iterations=100,
    )
    state = loop.run("count to three")
    assert state.iteration == 3
    assert state.exit_reason == "Goal satisfied"


def test_no_progress_exit():
    """Repeated tool failures trip the no-progress safety net."""

    class FailingAgent(Agent):
        def think(self, state):
            return Action(tool="broken", args={})

        def act(self, state, action):
            action.error = "boom"
            return action

    loop = AgentLoop(
        FailingAgent(),
        exit_conditions=[ec.no_progress(max_consecutive_failures=3)],
        hard_max_iterations=100,
    )
    state = loop.run("will fail")
    assert "consecutive failures" in state.exit_reason


def test_research_agent_collects_facts():
    """End-to-end: the example agent reaches its goal via the loop."""
    agent = ResearchAgent(llm=MockLLM(), target_facts=3)
    loop = AgentLoop(
        agent,
        exit_conditions=[ec.goal_satisfied(agent.is_done, "done")],
        hard_max_iterations=20,
    )
    state = loop.run("Collect 3 facts about science", topic="science")
    assert state.finished
    assert len(state.result["facts"]) == 3
    assert state.exit_reason == "done"


def test_state_summary_is_serialisable():
    import json

    state = AgentState(goal="x")
    json.dumps(state.summary())  # must not raise
