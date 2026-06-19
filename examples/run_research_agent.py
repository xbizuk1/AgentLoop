"""Runnable example: an autonomous research loop.

Run it:

    python -m examples.run_research_agent --topic "space" --facts 3

Works out of the box with no API key (uses the offline MockLLM). Set
OPENAI_API_KEY (and `pip install openai`) to use a real model instead.
"""
from __future__ import annotations

import argparse
import json
import logging

from agentloop import AgentLoop
from agentloop.core import exit_conditions as ec
from agentloop.agents import ResearchAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the autonomous research agent loop.")
    parser.add_argument("--topic", default="interesting science", help="Topic to research")
    parser.add_argument("--facts", type=int, default=3, help="Number of verified facts to gather")
    parser.add_argument("--max-iters", type=int, default=20, help="Hard iteration cap")
    parser.add_argument("--time-budget", type=float, default=30.0, help="Time budget (seconds)")
    parser.add_argument("--verbose", action="store_true", help="Show loop logging")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    agent = ResearchAgent(target_facts=args.facts)

    loop = AgentLoop(
        agent=agent,
        exit_conditions=[
            ec.goal_satisfied(agent.is_done, label="Collected enough verified facts"),
            ec.no_progress(max_consecutive_failures=3),
            ec.time_budget(args.time_budget),
            ec.max_iterations(args.max_iters),
        ],
    )

    state = loop.run(
        goal=f"Collect {args.facts} verified facts about {args.topic}",
        topic=args.topic,
    )

    print("\n=== RUN SUMMARY ===")
    print(json.dumps(state.summary(), indent=2))


if __name__ == "__main__":
    main()
