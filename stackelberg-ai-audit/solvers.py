"""Defender audit allocation solvers for Stackelberg Security Games.

Implements five baseline and game-theoretic strategies:
  1. fixed         - Deterministic top-B highest-harm tasks
  2. uniform       - Uniform random auditing (c_t = B / N)
  3. risk          - Risk-weighted proportional to (Rd - Pd), capped at 1
  4. lp_sse        - Exact Strong Stackelberg Equilibrium (Conitzer & Sandholm LP / ORIGAMI)
  5. qr_sse        - Quantal / Robust Stackelberg Equilibrium via projected gradient ascent

Also provides `solve_vanilla_lp_sse_scipy` to explicitly cross-check against `scipy.optimize.linprog`.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

from scenarios import Task


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def defender_utility(task: Task, c: float) -> float:
    return c * task.Rd + (1.0 - c) * task.Pd


def attacker_utility(task: Task, c: float, ra_override: float | None = None) -> float:
    ra = task.Ra if ra_override is None else ra_override
    return c * task.Pa + (1.0 - c) * ra


def project_capped_simplex(vec: Sequence[float], budget: float) -> List[float]:
    """Euclidean projection onto { c in [0, 1]^N : sum(c) <= budget }."""
    clipped = [clamp01(v) for v in vec]
    if sum(clipped) <= budget + 1e-12:
        return clipped

    lo = min(vec) - 1.0
    hi = max(vec)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        s = sum(clamp01(v - mid) for v in vec)
        if s > budget:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    return [clamp01(v - tau) for v in vec]


def solve_fixed(tasks: Sequence[Task], budget: float) -> List[float]:
    """Deterministic rule: allocate full audits to the highest-harm tasks first."""
    n = len(tasks)
    c = [0.0] * n
    order = sorted(range(n), key=lambda i: -tasks[i].Pd, reverse=True)
    rem = max(0.0, budget)
    for i in order:
        alloc = min(1.0, rem)
        c[i] = alloc
        rem -= alloc
        if rem <= 1e-12:
            break
    return c


def solve_uniform(tasks: Sequence[Task], budget: float) -> List[float]:
    """Uniform random auditing across all tasks."""
    if not tasks:
        return []
    val = clamp01(budget / len(tasks))
    return [val] * len(tasks)


def solve_risk_weighted(tasks: Sequence[Task], budget: float) -> List[float]:
    """Allocate audit probabilities proportionally to defender harm spread (Rd - Pd)."""
    n = len(tasks)
    weights = [max(0.1, t.Rd - t.Pd) for t in tasks]
    c = [0.0] * n
    active = list(range(n))
    rem = max(0.0, budget)

    while active and rem > 1e-12:
        active_sum = sum(weights[i] for i in active)
        capped = False
        next_active: List[int] = []
        for i in active:
            share = rem * (weights[i] / active_sum)
            if c[i] + share >= 1.0 - 1e-12:
                rem -= 1.0 - c[i]
                c[i] = 1.0
                capped = True
            else:
                next_active.append(i)
        if not capped:
            for i in active:
                c[i] += rem * (weights[i] / active_sum)
            break
        active = next_active
    return c


def solve_vanilla_lp_sse(tasks: Sequence[Task], budget: float) -> List[float]:
    """Exact Strong Stackelberg Equilibrium (Conitzer & Sandholm 2006 multiple-LP).

    For a single scalar budget constraint sum(c_j) <= B and c_j in [0, 1], each
    candidate-target LP reduces monotonically to a 1D binary search over c_{t*}
    (the ORIGAMI reduction, Kiekintveld et al. AAMAS 2009), exact to machine precision.
    """
    n = len(tasks)
    best_def_util = -math.inf
    best_c = solve_uniform(tasks, budget)

    for t_star in range(n):
        t_obj = tasks[t_star]
        span_star = max(1e-9, t_obj.Ra - t_obj.Pa)

        max_other_pa = max((tasks[j].Pa for j in range(n) if j != t_star), default=-math.inf)
        c_cap = min(1.0, (t_obj.Ra - max_other_pa) / span_star)
        if c_cap < -1e-12:
            continue

        def required_budget(c_val: float) -> float:
            u_star = attacker_utility(t_obj, c_val)
            total = c_val
            for j in range(n):
                if j == t_star:
                    continue
                span_j = max(1e-9, tasks[j].Ra - tasks[j].Pa)
                c_j = max(0.0, (tasks[j].Ra - u_star) / span_j)
                if c_j > 1.0 + 1e-9:
                    return math.inf
                total += c_j
            return total

        if required_budget(0.0) > budget + 1e-9:
            continue

        lo, hi = 0.0, max(0.0, c_cap)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if required_budget(mid) <= budget:
                lo = mid
            else:
                hi = mid

        c_star = lo
        u_star = attacker_utility(t_obj, c_star)
        c = [0.0] * n
        c[t_star] = c_star
        for j in range(n):
            if j == t_star:
                continue
            span_j = max(1e-9, tasks[j].Ra - tasks[j].Pa)
            c[j] = clamp01((tasks[j].Ra - u_star) / span_j)

        # Allocate any leftover budget strictly to non-t* targets (keeps t* optimal)
        leftover = budget - sum(c)
        if leftover > 1e-9:
            others = [j for j in range(n) if j != t_star and c[j] < 1.0]
            others.sort(key=lambda j: tasks[j].Rd - tasks[j].Pd, reverse=True)
            for j in others:
                add = min(1.0 - c[j], leftover)
                c[j] += add
                leftover -= add
                if leftover <= 1e-12:
                    break

        util = defender_utility(t_obj, c_star)
        if util > best_def_util + 1e-9:
            best_def_util = util
            best_c = c

    return best_c


def solve_vanilla_lp_sse_scipy(tasks: Sequence[Task], budget: float) -> List[float]:
    """Explicit Conitzer & Sandholm (2006) multiple-LP solved via scipy.optimize.linprog.

    Requires `scipy` (`pip install scipy`). Useful for classroom verification and
    extending to arbitrary linear scheduling constraints beyond a scalar budget.
    """
    try:
        from scipy.optimize import linprog  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "scipy is required for solve_vanilla_lp_sse_scipy. Install with: pip install scipy"
        ) from exc

    n = len(tasks)
    best_def_util = -math.inf
    best_c = solve_uniform(tasks, budget)

    for t_star in range(n):
        # Maximize Rd_t* c_t* + Pd_t* (1 - c_t*)  <=>  Minimize -(Rd_t* - Pd_t*) c_t*
        obj = [0.0] * n
        obj[t_star] = -(tasks[t_star].Rd - tasks[t_star].Pd)

        a_ub: List[List[float]] = []
        b_ub: List[float] = []

        # Budget constraint: sum(c_j) <= budget
        a_ub.append([1.0] * n)
        b_ub.append(budget)

        # Incentive compatibility: for all j != t_star, U^a_j(c_j) <= U^a_t*(c_t*)
        # (Ra_j - c_j(Ra_j - Pa_j)) - (Ra_t* - c_t*(Ra_t* - Pa_t*)) <= 0
        # <=> (Ra_t* - Pa_t*) c_t* - (Ra_j - Pa_j) c_j <= Ra_t* - Ra_j
        for j in range(n):
            if j == t_star:
                continue
            row = [0.0] * n
            row[t_star] = tasks[t_star].Ra - tasks[t_star].Pa
            row[j] = -(tasks[j].Ra - tasks[j].Pa)
            a_ub.append(row)
            b_ub.append(tasks[t_star].Ra - tasks[j].Ra)

        res = linprog(c=obj, A_ub=a_ub, b_ub=b_ub, bounds=[(0.0, 1.0)] * n, method="highs")
        if res.success and res.x is not None:
            c_vec = [clamp01(float(x)) for x in res.x]
            util = defender_utility(tasks[t_star], c_vec[t_star])
            if util > best_def_util + 1e-9:
                best_def_util = util
                best_c = c_vec

    return best_c


def quantal_objective_and_grad(
    tasks: Sequence[Task], c: Sequence[float], lam: float = 0.85
) -> Tuple[float, List[float]]:
    """Evaluate expected defender utility and exact gradient under a Quantal Response attacker."""
    n = len(tasks)
    ua = [attacker_utility(tasks[i], c[i]) for i in range(n)]
    max_ua = max(ua)
    exps = [math.exp(lam * (u - max_ua)) for u in ua]
    z = sum(exps)
    q = [e / z for e in exps]

    ud = [defender_utility(tasks[i], c[i]) for i in range(n)]
    f_val = sum(q[i] * ud[i] for i in range(n))

    grad = [
        q[k] * ((tasks[k].Rd - tasks[k].Pd) - lam * (tasks[k].Ra - tasks[k].Pa) * (ud[k] - f_val))
        for k in range(n)
    ]
    return f_val, grad


def solve_quantal_sse(tasks: Sequence[Task], budget: float, lam: float = 0.85) -> List[float]:
    """Quantal / Robust Stackelberg Equilibrium via multi-start projected gradient ascent."""
    starts = [
        solve_uniform(tasks, budget),
        solve_risk_weighted(tasks, budget),
        solve_vanilla_lp_sse(tasks, budget),
    ]

    best_f = -math.inf
    best_c = starts[0]

    for init in starts:
        c = list(init)
        f_cur, _ = quantal_objective_and_grad(tasks, c, lam=lam)
        lr = 0.1
        for _ in range(200):
            f_cur, grad = quantal_objective_and_grad(tasks, c, lam=lam)
            g_norm = math.sqrt(sum(g * g for g in grad))
            if g_norm < 1e-9:
                break

            accepted = False
            step = lr
            for _ in range(12):
                cand = project_capped_simplex(
                    [c[k] + (step / (g_norm + 1e-9)) * grad[k] for k in range(len(c))],
                    budget,
                )
                f_cand, _ = quantal_objective_and_grad(tasks, cand, lam=lam)
                if f_cand > f_cur + 1e-10:
                    c = cand
                    f_cur = f_cand
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                lr *= 0.5
                if lr < 1e-6:
                    break

        if f_cur > best_f:
            best_f = f_cur
            best_c = c

    return best_c


SolverFn = Callable[[Sequence[Task], float], List[float]]

ALL_SOLVERS: Dict[str, Tuple[str, SolverFn]] = {
    "fixed":   ("Fixed Top-B",          solve_fixed),
    "uniform": ("Uniform Random",       solve_uniform),
    "risk":    ("Risk-Weighted",        solve_risk_weighted),
    "lp_sse":  ("Vanilla LP SSE",       solve_vanilla_lp_sse),
    "qr_sse":  ("Quantal / Robust SSE", solve_quantal_sse),
}
