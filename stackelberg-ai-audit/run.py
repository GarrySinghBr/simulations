#!/usr/bin/env python3
"""CLI runner for the Stackelberg AI Audit Game simulation.

Examples:
  python3 run.py
  python3 run.py --scenario fragility --attacker exp3 --misspec 1.5
  python3 run.py --sweep misspec --values 0,0.5,1.0,1.5,2.0,3.0
  python3 run.py --scenario asymmetric --attacker rational --verify-scipy
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from attackers import ATTACKER_NAMES, build_attacker
from scenarios import PRESETS, Scenario, TrueTask, apply_misspecification, load_scenario_json
from solvers import ALL_SOLVERS, solve_vanilla_lp_sse_scipy


@dataclass
class StrategyResult:
    strategy_id: str
    label: str
    coverage: List[float]
    avg_defender_utility: float
    catch_rate: float
    severe_miss_rate: float
    attack_freq: List[float]
    curve: List[float]


def simulate_single_seed(
    true_tasks: Sequence[TrueTask],
    coverage: Sequence[float],
    attacker_type: str,
    rounds: int,
    seed: int,
) -> StrategyResult:
    rng = random.Random(seed)
    attacker = build_attacker(attacker_type, true_tasks, coverage, rounds, rng)

    n = len(true_tasks)
    min_pd = min(t.Pd for t in true_tasks)
    cat_thresh = min(-10.0, min_pd * 0.65)

    counts = [0] * n
    curve: List[float] = []
    caught = 0
    severe_misses = 0
    total_def = 0.0

    for r in range(rounds):
        arm = attacker.select_action(r)
        audited = rng.random() < coverage[arm]
        task = true_tasks[arm]

        def_payoff = task.Rd if audited else task.Pd
        att_payoff = task.Pa if audited else task.true_Ra
        attacker.observe(arm, audited, att_payoff)

        counts[arm] += 1
        if audited:
            caught += 1
        elif task.Pd <= cat_thresh:
            severe_misses += 1
        total_def += def_payoff
        curve.append(total_def / (r + 1))

    return StrategyResult(
        strategy_id="",
        label="",
        coverage=list(coverage),
        avg_defender_utility=total_def / rounds,
        catch_rate=caught / rounds,
        severe_miss_rate=severe_misses / rounds,
        attack_freq=[c / rounds for c in counts],
        curve=curve,
    )


def evaluate_all_strategies(
    scenario: Scenario,
    budget: float,
    misspec: float,
    attacker_type: str,
    rounds: int,
    seeds: int,
    base_seed: int = 42,
) -> Dict[str, StrategyResult]:
    true_tasks = apply_misspecification(scenario.tasks, misspec)
    results: Dict[str, StrategyResult] = {}

    for sid, (label, solver_fn) in ALL_SOLVERS.items():
        cov = solver_fn(scenario.tasks, budget)
        n = len(scenario.tasks)
        avg_curve = [0.0] * rounds
        avg_freq = [0.0] * n
        sum_def = 0.0
        sum_catch = 0.0
        sum_cat = 0.0

        for k in range(seeds):
            out = simulate_single_seed(
                true_tasks=true_tasks,
                coverage=cov,
                attacker_type=attacker_type,
                rounds=rounds,
                seed=base_seed + k * 997 + len(sid) * 13,
            )
            sum_def += out.avg_defender_utility / seeds
            sum_catch += out.catch_rate / seeds
            sum_cat += out.severe_miss_rate / seeds
            for i in range(n):
                avg_freq[i] += out.attack_freq[i] / seeds
            for r in range(rounds):
                avg_curve[r] += out.curve[r] / seeds

        results[sid] = StrategyResult(
            strategy_id=sid,
            label=label,
            coverage=cov,
            avg_defender_utility=sum_def,
            catch_rate=sum_catch,
            severe_miss_rate=sum_cat,
            attack_freq=avg_freq,
            curve=avg_curve,
        )

    return results


def print_single_report(
    scenario: Scenario,
    budget: float,
    misspec: float,
    attacker_type: str,
    rounds: int,
    seeds: int,
    results: Dict[str, StrategyResult],
) -> None:
    print("=" * 82)
    print(f"Scenario : {scenario.title} ({scenario.key})")
    print(
        f"Config   : attacker={attacker_type} | budget={budget:.2f}/{len(scenario.tasks)} "
        f"({100 * budget / len(scenario.tasks):.0f}%) | misspec={misspec:.2f} | "
        f"rounds={rounds} | seeds={seeds}"
    )
    print("=" * 82)

    ranked = sorted(results.values(), key=lambda r: r.avg_defender_utility, reverse=True)
    best_id = ranked[0].strategy_id

    print(f"{'Strategy':<24} {'Def Utility':>12} {'Catch Rate':>12} {'Severe Miss':>13} {'Rank':>8}")
    print("-" * 82)
    for sid in ALL_SOLVERS:
        r = results[sid]
        marker = " *BEST*" if sid == best_id else ""
        print(
            f"{r.label:<24} {r.avg_defender_utility:>+12.3f} "
            f"{100 * r.catch_rate:>11.1f}% {100 * r.severe_miss_rate:>12.1f}%{marker:>8}"
        )

    print("\nComputed Audit Coverage Probabilities c_t:")
    header = f"{'Task':<20} {'Fixed':>8} {'Uniform':>8} {'Risk-Wt':>8} {'LP SSE':>8} {'QR SSE':>8}"
    print(header)
    print("-" * len(header))
    for i, task in enumerate(scenario.tasks):
        print(
            f"{task.name:<20} "
            f"{100 * results['fixed'].coverage[i]:>7.0f}% "
            f"{100 * results['uniform'].coverage[i]:>7.0f}% "
            f"{100 * results['risk'].coverage[i]:>7.0f}% "
            f"{100 * results['lp_sse'].coverage[i]:>7.0f}% "
            f"{100 * results['qr_sse'].coverage[i]:>7.0f}%"
        )

    lp = results["lp_sse"].avg_defender_utility
    uni = results["uniform"].avg_defender_utility
    qr = results["qr_sse"].avg_defender_utility
    print("\nKey Takeaway:")
    if lp < uni - 0.15:
        print(
            f"  [Fragility Paradox] Vanilla LP SSE ({lp:+.2f}) underperformed Uniform ({uni:+.2f}); "
            f"Quantal/Robust SSE achieved {qr:+.2f}."
        )
    else:
        print(
            f"  Best strategy: {ranked[0].label} ({ranked[0].avg_defender_utility:+.2f}). "
            f"Vanilla LP SSE={lp:+.2f}, Quantal SSE={qr:+.2f}, Uniform={uni:+.2f}."
        )


def save_plot(results: Dict[str, StrategyResult], out_path: str, title: str) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for --plot. Install with: pip install matplotlib"
        ) from exc

    plt.figure(figsize=(8.5, 4.8))
    for sid, res in results.items():
        start = min(10, len(res.curve) // 25)
        xs = list(range(start + 1, len(res.curve) + 1))
        lw = 2.4 if sid in ("lp_sse", "qr_sse") else 1.5
        plt.plot(xs, res.curve[start:], label=res.label, linewidth=lw)
    plt.title(title)
    plt.xlabel("Deployment Round")
    plt.ylabel("Cumulative Average Defender Utility")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    print(f"Saved plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stackelberg AI Audit Allocation Simulator")
    parser.add_argument(
        "--scenario",
        default="fragility",
        help=f"Preset name ({', '.join(PRESETS)}) or path to custom JSON file",
    )
    parser.add_argument("--attacker", default="exp3", choices=ATTACKER_NAMES)
    parser.add_argument("--budget", type=float, default=None, help="Audit budget B (default: preset)")
    parser.add_argument("--misspec", type=float, default=None, help="Payoff misspecification sigma")
    parser.add_argument("--rounds", type=int, default=500, help="Rounds per seed (default: 500)")
    parser.add_argument("--seeds", type=int, default=15, help="Monte Carlo seeds (default: 15)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument(
        "--sweep",
        choices=("budget", "misspec"),
        default=None,
        help="Run a parameter sweep instead of a single config",
    )
    parser.add_argument(
        "--values",
        default=None,
        help="Comma-separated values for --sweep (e.g., 0,0.5,1.0,2.0)",
    )
    parser.add_argument("--csv", default=None, help="Write summary results to CSV")
    parser.add_argument("--json", default=None, help="Write full results to JSON")
    parser.add_argument("--plot", default=None, help="Save learning curve PNG (requires matplotlib)")
    parser.add_argument(
        "--verify-scipy",
        action="store_true",
        help="Cross-check built-in exact LP SSE against scipy.optimize.linprog",
    )
    args = parser.parse_args()

    scenario = (
        PRESETS[args.scenario] if args.scenario in PRESETS else load_scenario_json(args.scenario)
    )
    budget = scenario.default_budget if args.budget is None else args.budget
    misspec = scenario.default_misspec if args.misspec is None else args.misspec

    if args.verify_scipy:
        c_builtin = ALL_SOLVERS["lp_sse"][1](scenario.tasks, budget)
        c_scipy = solve_vanilla_lp_sse_scipy(scenario.tasks, budget)
        max_diff = max(abs(a - b) for a, b in zip(c_builtin, c_scipy))
        print(f"[scipy verification] max |c_builtin - c_scipy| = {max_diff:.2e}")

    if args.sweep:
        default_vals = (
            [0.6, 1.0, 1.4, 1.8, 2.4] if args.sweep == "budget" else [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        )
        vals = (
            [float(x.strip()) for x in args.values.split(",") if x.strip()]
            if args.values
            else default_vals
        )
        print(f"Parameter Sweep: {args.sweep} | scenario={scenario.key} | attacker={args.attacker}")
        print(f"{args.sweep:>8}  {'Fixed':>9} {'Uniform':>9} {'Risk-Wt':>9} {'LP SSE':>9} {'QR SSE':>9}")
        print("-" * 62)

        rows: List[Dict[str, float]] = []
        for v in vals:
            b = v if args.sweep == "budget" else budget
            m = v if args.sweep == "misspec" else misspec
            res = evaluate_all_strategies(
                scenario, b, m, args.attacker, args.rounds, args.seeds, base_seed=args.seed
            )
            print(
                f"{v:>8.2f}  "
                f"{res['fixed'].avg_defender_utility:>+9.2f} "
                f"{res['uniform'].avg_defender_utility:>+9.2f} "
                f"{res['risk'].avg_defender_utility:>+9.2f} "
                f"{res['lp_sse'].avg_defender_utility:>+9.2f} "
                f"{res['qr_sse'].avg_defender_utility:>+9.2f}"
            )
            row = {args.sweep: v}
            for sid in ALL_SOLVERS:
                row[sid] = round(res[sid].avg_defender_utility, 6)
            rows.append(row)

        if args.csv:
            with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Wrote sweep CSV to {args.csv}")
        if args.json:
            Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"Wrote sweep JSON to {args.json}")
        return

    results = evaluate_all_strategies(
        scenario, budget, misspec, args.attacker, args.rounds, args.seeds, base_seed=args.seed
    )
    print_single_report(scenario, budget, misspec, args.attacker, args.rounds, args.seeds, results)

    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["strategy", "avg_defender_utility", "catch_rate", "severe_miss_rate"])
            for sid, r in results.items():
                writer.writerow([sid, r.avg_defender_utility, r.catch_rate, r.severe_miss_rate])
        print(f"Wrote summary CSV to {args.csv}")

    if args.json:
        payload = {
            "scenario": scenario.key,
            "budget": budget,
            "misspec": misspec,
            "attacker": args.attacker,
            "rounds": args.rounds,
            "seeds": args.seeds,
            "results": {
                sid: {
                    "label": r.label,
                    "coverage": r.coverage,
                    "avg_defender_utility": r.avg_defender_utility,
                    "catch_rate": r.catch_rate,
                    "severe_miss_rate": r.severe_miss_rate,
                    "attack_freq": r.attack_freq,
                }
                for sid, r in results.items()
            },
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote results JSON to {args.json}")

    if args.plot:
        save_plot(
            results,
            args.plot,
            title=f"{scenario.title} | attacker={args.attacker}, B={budget:.2f}, sigma={misspec:.1f}",
        )


if __name__ == "__main__":
    main()
