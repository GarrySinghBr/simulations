# simulations

A collection of self-contained research simulations across game theory, AI safety, multi-agent systems, and machine learning.

## Repository Rules

1. **One folder = one simulation.** Every top-level directory is an independent, self-contained simulation project.
2. **Every folder must include run instructions.** Each simulation directory must contain a `README.md` explaining:
   - What question or model the simulation explores
   - Prerequisites / setup (prefer zero-dependency or a local `requirements.txt`)
   - Exact commands to run it and reproduce key findings
3. **Keep simulations reproducible.** Use deterministic random seeds by default and log configuration parameters with results.

## Simulations Index

| Folder | Topic | Stack | Description |
| :--- | :--- | :--- | :--- |
| [`stackelberg-ai-audit/`](./stackelberg-ai-audit/) | Game Theory & AI Safety | Python 3 (stdlib + optional `scipy`/`matplotlib`), Offline HTML | Compares Fixed, Uniform, Risk-Weighted, Vanilla LP Strong Stackelberg Equilibrium (SSE), and Quantal/Robust Stackelberg audit allocation against rational, noisy, EXP3 bandit, sliding-window, and pluggable LLM attackers. Inspired by Kim et al. (AAMAS 2026, [arXiv:2602.07259](https://arxiv.org/abs/2602.07259)). |

## Adding a New Simulation

1. Create a new top-level folder using `kebab-case`, e.g. `my-new-sim/`.
2. Add a `README.md` with clear setup and run instructions.
3. Add a row to the **Simulations Index** table above.
