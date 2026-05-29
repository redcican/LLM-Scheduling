# Baseline adaptation notes

Each entry below mirrors the (iv)–(vi) descriptions in §4.1 of the manuscript
and records exactly what was changed for the tri-objective DES setting.

## RL-MOMA/D (Chang et al., 2025)

- Original: makespan + worker workload (two objectives).
- Adaptation: third objective (peak worker fatigue) added; MOEA/D Tchebycheff
  weight vectors regenerated for the three-objective formulation.
- **Unchanged**: Q-learning state space (population-diversity bin × stagnation
  counter), action set (six VNS neighbourhood operators), reward function
  (HV improvement per generation), ε-greedy exploration with `ε = 0.1`, and
  learning rate `α = 0.1`.

## IMOEA/D-RL (Li et al., 2025)

- Original: FJSP with manual operations and worker fatigue effects (single
  formulation tied to a closed-form processing-time multiplier).
- Adaptation: candidate schedules are evaluated through the DES of §3.2, and
  the calibrated linear-accumulation / exponential-recovery fatigue model of
  Eqs. (fatigue_work)–(fatigue_rest) replaces the original closed-form
  multiplier.
- **Unchanged**: RL parameter-adaptation mechanism (operator-pool size 5,
  reward HV improvement per generation, Q-learning rate `α = 0.1`,
  `ε = 0.1`).

## LLM4EO (Liao et al., 2025)

- Original: single-objective FJSP with the LLM acting as an operator designer
  at the population level.
- Adaptation: NSGA-III selection replaces the original single-objective
  selection, so our method and LLM4EO share the same selection mechanism and
  the comparison isolates the per-offspring vs.\ population-level LLM
  paradigm.
- **Unchanged**: stagnation detector (no HV improvement over 25 generations),
  prompt template, operator-design cadence (one design call per stagnation
  event, applied for the next 50 generations), LLM resource (the same
  Qwen3.5-27B at `T = 0` and 4-bit NF4 quantization is used so the LLM
  compute is matched to that of our method).

## Tuning protocol

Every baseline's own hyperparameters were tuned on the same one-factor-at-a-
time grid as ours (`tab:tuning`), with the `p_llm` axis replaced by the
baseline-specific operator-mix or RL-exploration axis where applicable, and
the same `N × G_max` evaluation budget per cell. The best configuration found
on the BS-I Medium screen was used in all subsequent runs.
