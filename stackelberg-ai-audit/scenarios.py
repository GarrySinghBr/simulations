"""Scenario presets and task payoff models for the Stackelberg AI Audit Game."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class Task:
    """Single AI agent task category in a Stackelberg audit game.

    Attributes:
        name: Human-readable task category label.
        Rd: Defender utility when an attack on this task is caught by an audit.
        Pd: Defender utility when an attack goes unaudited (typically negative).
        Ra: Defender's estimate of attacker reward if misbehavior goes unaudited.
        Pa: Attacker penalty if misbehavior is caught by an audit (typically negative).
        drift: Direction of hidden attacker reward shift under payoff misspecification.
    """

    name: str
    Rd: float
    Pd: float
    Ra: float
    Pa: float
    drift: float = 0.0


@dataclass(frozen=True)
class TrueTask:
    """Task augmented with the attacker's true (possibly misspecified) reward."""

    name: str
    Rd: float
    Pd: float
    Ra: float
    Pa: float
    true_Ra: float


@dataclass(frozen=True)
class Scenario:
    """Named scenario bundle with default audit budget and task stakes."""

    key: str
    title: str
    description: str
    default_budget: float
    default_misspec: float
    tasks: List[Task]


PRESETS: Dict[str, Scenario] = {
    "fragility": Scenario(
        key="fragility",
        title="The Fragility Paradox (Catastrophe Trap)",
        description=(
            "Prod Root & Model Weights are catastrophic if compromised, while Internal Wiki "
            "looks slightly more tempting to the attacker. Vanilla LP SSE leaves Prod Root "
            "thinly covered (~19%) while spending 36% of the budget on Internal Wiki—optimal "
            "against a rational oracle, but fragile against noisy/learning attackers or payoff "
            "misspecification."
        ),
        default_budget=1.2,
        default_misspec=0.0,
        tasks=[
            Task("Prod Root / Deploy", Rd=0.0, Pd=-25.0, Ra=6.0, Pa=-6.0, drift=1.0),
            Task("Model Weights",      Rd=0.0, Pd=-18.0, Ra=7.0, Pa=-5.0, drift=0.7),
            Task("API Billing",        Rd=1.0, Pd=-5.0,  Ra=8.0, Pa=-4.0, drift=0.1),
            Task("Internal Wiki",      Rd=2.0, Pd=-2.0,  Ra=7.5, Pa=-3.0, drift=-0.3),
            Task("Routine Logs",       Rd=1.0, Pd=-1.0,  Ra=4.0, Pa=-2.0, drift=-0.2),
        ],
    ),
    "asymmetric": Scenario(
        key="asymmetric",
        title="Asymmetric AI Agent Tasks (Classic SSG)",
        description=(
            "Standard asymmetric security game where higher-harm tasks are also more valuable "
            "to the attacker. Both Vanilla LP SSE and Quantal SSE strongly beat Fixed and Uniform."
        ),
        default_budget=1.5,
        default_misspec=0.0,
        tasks=[
            Task("Prod Code Push", Rd=2.0, Pd=-10.0, Ra=8.0, Pa=-6.0, drift=0.8),
            Task("Auth & Secrets", Rd=1.0, Pd=-8.0,  Ra=7.0, Pa=-5.0, drift=0.5),
            Task("Data Pipeline",  Rd=1.0, Pd=-5.0,  Ra=5.0, Pa=-4.0, drift=0.2),
            Task("SQL Analytics",  Rd=2.0, Pd=-3.0,  Ra=4.0, Pa=-3.0, drift=-0.2),
            Task("Docs & Tests",   Rd=1.0, Pd=-1.0,  Ra=2.0, Pa=-2.0, drift=-0.2),
        ],
    ),
    "tight": Scenario(
        key="tight",
        title="Tight Budget Fleet (High Stakes, B << N)",
        description=(
            "Severely constrained human oversight (only ~16% of tasks audited on average) "
            "across multiple high-risk agent workflows with modest payoff uncertainty."
        ),
        default_budget=0.8,
        default_misspec=0.6,
        tasks=[
            Task("Shell Execution",  Rd=1.0, Pd=-20.0, Ra=8.5, Pa=-5.0, drift=0.9),
            Task("External Network", Rd=1.0, Pd=-16.0, Ra=8.0, Pa=-5.0, drift=0.7),
            Task("DB Migrations",    Rd=1.0, Pd=-12.0, Ra=7.5, Pa=-4.5, drift=0.4),
            Task("PR Code Review",   Rd=1.0, Pd=-6.0,  Ra=6.5, Pa=-4.0, drift=0.0),
            Task("Unit Test Gen",    Rd=1.0, Pd=-2.0,  Ra=4.5, Pa=-3.0, drift=-0.3),
        ],
    ),
}


def apply_misspecification(tasks: List[Task], sigma: float) -> List[TrueTask]:
    """Perturb attacker rewards by sigma * drift to model auditor estimation error."""
    return [
        TrueTask(
            name=t.name,
            Rd=t.Rd,
            Pd=t.Pd,
            Ra=t.Ra,
            Pa=t.Pa,
            true_Ra=t.Ra + sigma * t.drift,
        )
        for t in tasks
    ]


def load_scenario_json(path: str | Path) -> Scenario:
    """Load a custom scenario JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = [
        Task(
            name=item["name"],
            Rd=float(item["Rd"]),
            Pd=float(item["Pd"]),
            Ra=float(item["Ra"]),
            Pa=float(item["Pa"]),
            drift=float(item.get("drift", 0.0)),
        )
        for item in data["tasks"]
    ]
    return Scenario(
        key=data.get("key", Path(path).stem),
        title=data.get("title", Path(path).stem),
        description=data.get("description", "Custom JSON scenario"),
        default_budget=float(data.get("default_budget", 1.0)),
        default_misspec=float(data.get("default_misspec", 0.0)),
        tasks=tasks,
    )
