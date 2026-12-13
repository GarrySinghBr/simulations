# Stackelberg AI Audit Allocation Simulator

A self-contained game-theoretic simulation studying how to allocate a scarce human/compute **audit budget** across AI agent tasks when the agent can **adapt or learn** where checks happen.

Inspired by:
* Kim, Choo, Neoh & Tambe (2026), *"Incentive-Aware AI Safety via Strategic Resource Allocation: A Stackelberg Security Games Perspective"* (AAMAS 2026 Blue Sky Ideas, [arXiv:2602.07259](https://arxiv.org/abs/2602.07259)).
* Conitzer & Sandholm (2006), *"Computing the Optimal Strategy to Commit to"* (ACM EC 2006).
* Nguyen et al. (2013), *"Analyzing the Effectiveness of Adversary Modeling in Security Games"* (AAAI 2013).
* Deng, Schneider & Sivan (2019), *"Strategizing against No-Regret Learners"* (NeurIPS 2019, [arXiv:1909.13861](https://arxiv.org/abs/1909.13861)).

---

## How to Run

### Option 1: Interactive Browser Sandbox (Zero Setup)
Open `interactive.html` directly in any browser (works completely offline):

```bash
open interactive.html   # macOS
```

### Option 2: Python CLI (Zero External Dependencies Required)
Requires **Python 3.10+**. No `pip install` needed for core runs.

```bash
cd stackelberg-ai-audit

# Default run: Fragility Paradox preset against an EXP3 bandit learner
python3 run.py

# Compare all strategies against a rational oracle vs. EXP3 vs. finite-memory attacker
python3 run.py --scenario fragility --attacker rational
python3 run.py --scenario fragility --attacker exp3
python3 run.py --scenario fragility --attacker window

# Sweep payoff misspecification (watch Vanilla LP SSE collapse vs. Quantal SSE)
python3 run.py --scenario fragility --attacker exp3 --sweep misspec --values 0,0.5,1.0,1.5,2.0,3.0

# Sweep audit budget B on the asymmetric tasks scenario
python3 run.py --scenario asymmetric --attacker exp3 --sweep budget --values 0.6,1.0,1.4,1.8,2.4

# Export results to CSV / JSON
python3 run.py --scenario fragility --attacker exp3 --csv results.csv --json results.json
```

### Optional Extras (Plotting & `scipy` Verification)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Cross-check built-in exact LP solver against scipy.optimize.linprog
python3 run.py --scenario asymmetric --attacker rational --verify-scipy

# Save a learning-curve PNG plot
python3 run.py --scenario fragility --attacker exp3 --misspec 1.5 --plot curve.png
```

### Option 3: Plug In a Real LLM Attacker (OpenAI / OpenRouter / Local Ollama)
`attackers.py` includes a zero-dependency OpenAI-compatible LLM attacker that learns in-context from recent audit outcomes:

```bash
# Example with hosted API (start with small --rounds and --seeds!)
export LLM_API_KEY="sk-..."
export LLM_MODEL="gpt-4o-mini"
python3 run.py --scenario fragility --attacker llm --rounds 30 --seeds 1

# Example with local Ollama
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3.2"
python3 run.py --scenario fragility --attacker llm --rounds 30 --seeds 1
```

### Run Unit Tests

```bash
python3 -m unittest test_sim.py -v
```

---

## What Is Being Simulated

An auditor (Defender) oversees $N$ AI agent task categories with a limited audit budget $B < N$, choosing audit probabilities $c_t \in [0, 1]$ with $\sum_{t=1}^N c_t \le B$.

If the agent attempts misbehavior on task $t$:
* With probability $c_t$ (**audited / caught**): defender gets $R^d_t$, attacker gets $P^a_t$.
* With probability $1 - c_t$ (**unaudited / succeeds**): defender suffers $P^d_t$, attacker gets $R^a_{\text{true}, t} = R^a_t + \sigma \cdot \text{drift}_t$.

### Defender Strategies (`solvers.py`)
1. **`fixed`** — Deterministic rule auditing the top-$B$ highest-harm tasks.
2. **`uniform`** — Uniform random auditing ($c_t = B / N$).
3. **`risk`** — Probability proportional to defender harm spread $(R^d_t - P^d_t)$, capped at $1$.
4. **`lp_sse`** — Exact Strong Stackelberg Equilibrium (Conitzer & Sandholm multiple-LP via ORIGAMI reduction).
5. **`qr_sse`** — Quantal / Robust Stackelberg Equilibrium maximizing expected defender utility against a boundedly rational softmax attacker.

### Attacker Models (`attackers.py`)
1. **`rational`** — Theoretical oracle knowing $c_t$ upfront and always best-responding.
2. **`quantal`** — Boundedly rational softmax attacker over true expected utilities.
3. **`exp3`** — Adversarial multi-armed bandit learning purely from caught/uncaught feedback.
4. **`window`** — Sliding-window $\varepsilon$-greedy learner (finite 30-round context window).
5. **`llm`** — Real LLM agent adapting in-context over recent rounds.

---

## Files

* `run.py` — Main CLI runner (single experiments, sweeps, CSV/JSON/plot export)
* `solvers.py` — All five defender strategies + optional `scipy.optimize.linprog` cross-check
* `attackers.py` — Rational, Quantal, EXP3, Sliding-Window, and OpenAI-compatible LLM attackers
* `scenarios.py` — Built-in presets (`fragility`, `asymmetric`, `tight`) and custom JSON loader
* `interactive.html` — Offline-ready interactive browser simulator
* `test_sim.py` — Unit tests checking LP optimality, budget feasibility, gradients, and reproducibility
