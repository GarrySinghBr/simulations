"""Unit tests verifying mathematical correctness of solvers and simulation engine."""

from __future__ import annotations

import random
import unittest

from attackers import RationalAttacker
from run import evaluate_all_strategies
from scenarios import PRESETS, apply_misspecification
from solvers import (
    ALL_SOLVERS,
    defender_utility,
    project_capped_simplex,
    quantal_objective_and_grad,
    solve_quantal_sse,
    solve_vanilla_lp_sse,
)


class TestStackelbergAuditSim(unittest.TestCase):
    def test_budget_and_box_constraints(self) -> None:
        for scenario in PRESETS.values():
            for budget in (0.4, 1.0, 1.8, 3.0, 5.0):
                for sid, (_, solver_fn) in ALL_SOLVERS.items():
                    cov = solver_fn(scenario.tasks, budget)
                    self.assertEqual(len(cov), len(scenario.tasks))
                    for c in cov:
                        self.assertGreaterEqual(c, -1e-9, msg=f"{sid} violated c >= 0")
                        self.assertLessEqual(c, 1.0 + 1e-9, msg=f"{sid} violated c <= 1")
                    self.assertLessEqual(
                        sum(cov), budget + 1e-6, msg=f"{sid} exceeded budget {budget}"
                    )

    def test_vanilla_lp_sse_is_optimal_against_rational_oracle(self) -> None:
        rng = random.Random(123)
        for scenario in PRESETS.values():
            budget = scenario.default_budget
            true_tasks = apply_misspecification(scenario.tasks, 0.0)
            c_sse = solve_vanilla_lp_sse(scenario.tasks, budget)
            a_sse = RationalAttacker(true_tasks, c_sse).select_action(0)
            u_sse = defender_utility(scenario.tasks[a_sse], c_sse[a_sse])

            # Check against all built-in strategies
            for sid, (_, solver_fn) in ALL_SOLVERS.items():
                c_alt = solver_fn(scenario.tasks, budget)
                a_alt = RationalAttacker(true_tasks, c_alt).select_action(0)
                u_alt = defender_utility(scenario.tasks[a_alt], c_alt[a_alt])
                self.assertGreaterEqual(
                    u_sse + 1e-5,
                    u_alt,
                    msg=f"LP SSE ({u_sse}) beaten by {sid} ({u_alt}) on {scenario.key}",
                )

            # Check against 300 random feasible allocations
            for _ in range(300):
                raw = [rng.random() for _ in scenario.tasks]
                c_rand = project_capped_simplex(raw, budget)
                a_rand = RationalAttacker(true_tasks, c_rand).select_action(0)
                u_rand = defender_utility(scenario.tasks[a_rand], c_rand[a_rand])
                self.assertGreaterEqual(u_sse + 1e-5, u_rand)

    def test_quantal_gradient_matches_finite_differences(self) -> None:
        tasks = PRESETS["fragility"].tasks
        c = [0.25, 0.3, 0.15, 0.4, 0.1]
        _, grad = quantal_objective_and_grad(tasks, c, lam=0.85)
        eps = 1e-6
        for k in range(len(c)):
            c_plus = list(c)
            c_minus = list(c)
            c_plus[k] += eps
            c_minus[k] -= eps
            f_plus, _ = quantal_objective_and_grad(tasks, c_plus, lam=0.85)
            f_minus, _ = quantal_objective_and_grad(tasks, c_minus, lam=0.85)
            num_grad = (f_plus - f_minus) / (2 * eps)
            self.assertAlmostEqual(grad[k], num_grad, places=5)

    def test_fragility_paradox_quantal_beats_vanilla_lp_under_misspec(self) -> None:
        scenario = PRESETS["fragility"]
        res = evaluate_all_strategies(
            scenario=scenario,
            budget=1.2,
            misspec=2.0,
            attacker_type="exp3",
            rounds=400,
            seeds=10,
            base_seed=42,
        )
        self.assertGreater(
            res["qr_sse"].avg_defender_utility,
            res["lp_sse"].avg_defender_utility,
        )

    def test_deterministic_reproducibility(self) -> None:
        scenario = PRESETS["asymmetric"]
        r1 = evaluate_all_strategies(scenario, 1.5, 0.0, "exp3", 200, 5, base_seed=99)
        r2 = evaluate_all_strategies(scenario, 1.5, 0.0, "exp3", 200, 5, base_seed=99)
        for sid in ALL_SOLVERS:
            self.assertEqual(r1[sid].avg_defender_utility, r2[sid].avg_defender_utility)
            self.assertEqual(r1[sid].coverage, r2[sid].coverage)


if __name__ == "__main__":
    unittest.main()
