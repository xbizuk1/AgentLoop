# 🔁 agentloop

> **Autonomous agent loops** — repeatable, goal-driven workflows that run until an exit condition is met.

`agentloop` is a tiny, dependency-free Python engine that implements the canonical
autonomous-agent cycle:

```
   ┌──────────────────────────────────────────────────────────────┐
   │                                                                │
   ▼                                                                │
PERCEIVE  ──►  THINK  ──►  ACT (use a tool)  ──►  EVALUATE  ──► exit? ─┘  (no)
                                                                  │
                                                                 (yes)
                                                                  ▼
                                                                 STOP
```

The agent keeps iterating toward a **goal** and **stops automatically** the moment
an **exit condition** trips — goal satisfied, max iterations hit, time budget
exceeded, or repeated failure detected. No infinite loops, by construction.

---

## ✨ Why this exists

Most "agent" demos are one-shot prompt → response. Real autonomy needs a **loop**:
the agent observes, decides, acts, checks whether it's done, and repeats. The hard
part isn't the LLM call — it's the **orchestration**: counting iterations, capturing
errors, and knowing **when to stop**. `agentloop` gives you exactly that, and nothing else.

- 🧩 **Framework-agnostic** — the engine knows nothing about LLMs or HTTP. Plug in any logic.
- 🛑 **Self-terminating** — composable exit conditions guarantee the loop always ends.
- 🪶 **Zero runtime dependencies** — pure standard library. Works offline out of the box.
- 🔬 **Tested** — a `pytest` suite covers the engine and exit logic.

---

## 📖 Use case (shipped example)

**Autonomous Research-and-Report Agent.** You give it a topic and a target number of
facts. Each iteration it asks an LLM for one new fact, verifies it with a tool, and
stores it if valid. The loop ends when it has gathered enough verified facts — or
when a safety net trips.

```
Goal: "Collect 3 verified facts about space"

iter 1: think -> "The Earth orbits the Sun every 365.25 days."  -> verify ✅ (1/3)
iter 2: think -> "Octopuses have three hearts."                 -> verify ✅ (2/3)
iter 3: think -> "The speed of light is ~299,792 km/s."         -> verify ✅ (3/3)
EXIT: "Collected enough verified facts"
```

The same engine works for support-ticket triage, data enrichment, web monitoring,
test-fix loops, etc. — just swap the goal, tools, and exit conditions.

---

## 📁 Folder structure

```
agentloop/
├── agentloop/                  # the installable package
│   ├── __init__.py             # public API (AgentLoop, Agent, AgentState, ...)
│   ├── core/
│   │   ├── loop.py             # ⭐ the loop engine + Agent base class
│   │   ├── state.py            # AgentState: the agent's memory across iterations
│   │   └── exit_conditions.py  # composable stop rules (the "exit condition" logic)
│   ├── tools/
│   │   └── registry.py         # ToolRegistry: capabilities the agent can invoke
│   ├── llm/
│   │   └── provider.py         # LLM abstraction (offline MockLLM + optional OpenAILLM)
│   └── agents/
│       └── research_agent.py   # the example autonomous research agent
├── examples/
│   └── run_research_agent.py   # runnable CLI demo
├── tests/
│   └── test_loop.py            # pytest suite
├── requirements.txt            # dev + optional deps (core needs none)
├── pyproject.toml              # packaging / build config
├── .gitignore
├── LICENSE                     # MIT
└── README.md
```

---

## 🛠️ Tools & requirements

| Tool | Purpose | Required? |
|------|---------|-----------|
| **Python ≥ 3.9** | Runtime | ✅ Required |
| **pip / venv** | Install deps & isolate env | ✅ Recommended |
| **pytest** | Run the test suite | 🔧 Dev only |
| **openai** | Use a real LLM instead of the offline mock | ⭕ Optional |
| **git** | Version control / push to GitHub | ⭕ Optional |

The **core engine has no third-party runtime dependencies** — it runs on the standard
library alone. `pytest` is only needed for tests; `openai` only if you want a real model.

---

## 🚀 Installation

```bash
# 1. Clone (or unzip the archive)
git clone https://github.com/<your-username>/agentloop.git
cd agentloop

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install the package + dev tools
pip install -e ".[dev]"

# 4. (Optional) enable the real LLM provider
pip install -e ".[openai]"
export OPENAI_API_KEY="sk-..."   # Windows: set OPENAI_API_KEY=sk-...
```

---

## ▶️ Quick start

Run the shipped example (works offline, no API key needed):

```bash
python -m examples.run_research_agent --topic "space" --facts 3 --verbose
```

Sample output:

```json
{
  "goal": "Collect 3 verified facts about space",
  "iterations": 3,
  "elapsed_seconds": 0.001,
  "actions_taken": 3,
  "finished": true,
  "exit_reason": "Collected enough verified facts",
  "result": {
    "topic": "space",
    "facts": [
      "The Earth orbits the Sun once every 365.25 days.",
      "Water boils at 100 degrees Celsius at sea level.",
      "The speed of light in vacuum is about 299,792 km/s."
    ]
  }
}
```

---

## 🧑‍💻 Build your own agent loop

```python
from agentloop import Agent, AgentLoop
from agentloop.core import exit_conditions as ec
from agentloop.core.state import Action

class CountdownAgent(Agent):
    def think(self, state):
        n = state.scratchpad.setdefault("n", 5)
        state.scratchpad["n"] = n - 1
        return None  # no tool needed this iteration

loop = AgentLoop(
    CountdownAgent(),
    exit_conditions=[
        ec.goal_satisfied(lambda s: s.scratchpad["n"] <= 0, "reached zero"),
        ec.max_iterations(10),          # safety net
    ],
)
state = loop.run("count down to zero")
print(state.exit_reason)  # -> "reached zero"
```

**The three things you provide:**
1. **An `Agent`** — override `think()` (decide), and optionally `perceive()`, `act()`, `evaluate()`.
2. **Tools** (optional) — register functions in a `ToolRegistry` for the agent to call.
3. **Exit conditions** — compose `goal_satisfied`, `max_iterations`, `time_budget`, `no_progress`.

---

## 🧱 Core concepts

| Concept | Where | What it does |
|---------|-------|--------------|
| **AgentLoop** | `core/loop.py` | Drives perceive → think → act → evaluate; checks exit conditions; counts iterations. |
| **Agent** | `core/loop.py` | Base class. Your subclass supplies the per-iteration policy. |
| **AgentState** | `core/state.py` | The agent's memory: goal, iteration, scratchpad, action history, result. |
| **ExitCondition** | `core/exit_conditions.py` | A rule `state -> reason | None`. The loop stops on the first that trips. |
| **ToolRegistry** | `tools/registry.py` | Named functions the agent can invoke; captures errors safely. |
| **LLM** | `llm/provider.py` | Optional model interface. `MockLLM` (offline) or `OpenAILLM` (real). |

A hard `max_iterations` cap is **always** appended automatically — the loop can never run forever.

---

## ✅ Running the tests

```bash
pytest -q
```

---

## 📦 Export to a .zip for GitHub

If you received this as a folder:

```bash
zip -r agentloop.zip agentloop -x "*/__pycache__/*" "*.pyc"
```

Then create a repo on GitHub and push:

```bash
cd agentloop
git init
git add .
git commit -m "Initial commit: autonomous agent loop engine"
git branch -M main
git remote add origin https://github.com/<your-username>/agentloop.git
git push -u origin main
```

---

## 📝 License

MIT — see [LICENSE](LICENSE).
