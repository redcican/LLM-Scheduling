# Core code

This directory holds the reference implementation released alongside the
manuscript. The bundle is organised into the following modules; each maps onto
the corresponding section of the paper.

| Module                  | Maps to               | Purpose |
|-------------------------|-----------------------|---------|
| `des.py`                | §3.2 (DES evaluator)  | Event-driven simulator: state transitions, energy accounting, fatigue tracking, peak-fatigue tracker. |
| `formulation.py`        | §3.1 (problem MILP)   | Instance data structures, eligibility sets, deterministic overlays, scalarized compromise selection, and tiny exact-validation helpers. |
| `nsga3.py`              | §3.3 (algorithm)      | Reference-point NSGA-III-style selection, two-part chromosome encoding, discrete SBX-style crossover, and polynomial-mutation operators with eligible-replacement. |
| `llm_operator.py`       | Algorithm 2           | Prompt assembly, offline JSON-only LLM-compatible inference, JSON parsing, eligibility validation, fallback to the discrete SBX-style operator. |
| `heur_da_operator.py`   | §4.10 (attribution)   | Non-LLM domain-aware crossover with the same parent-objective information as the LLM. |
| `baselines/`            | §4.1 (iv)–(vi)        | NSGA-II, MOEA/D, RL-MOMA/D, IMOEA/D-RL, LLM4EO adaptations against the same DES oracle. |
| `metrics.py`            | §4.1, §4.7            | HV, IGD, Spacing, Friedman, Holm-Wilcoxon, Cliff's $\delta$. |
| `experiments.py`        | §4                    | Orchestrates the 30-replication runs across the BS-I/BS-II instances and the robustness regimes. |

`requirements.txt` at the bundle root pins the Python package versions; the
prompts under `../prompts/` and the configs under `../configs/` are consumed by
`llm_operator.py` and `experiments.py` respectively.
