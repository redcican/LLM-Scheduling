# LLM_Scheduling

## Layout

```
LLM_Scheduling/
├── README.md                  ← this file
├── requirements.txt           ← pinned Python package versions
├── prompts/
│   ├── system.txt             ← system instruction shared by crossover/mutation
│   ├── crossover.txt          ← per-call user-message template (crossover)
│   ├── mutation.txt           ← per-call user-message template (mutation)
│   └── examples/              ← worked input/output JSON pairs (audit trail)
├── configs/
│   ├── decoding.yaml          ← LLM decoding settings (T, top-p, seeds, …)
│   ├── seeds.json             ← optimization / overlay / stochastic seeds
│   └── hyperparameters.yaml   ← N, p_llm, p_mut, η_c, η_m, reference points
├── code/                      ← reference implementation (see code/README.md)
│   └── README.md              ← module map (DES, NSGA-III, LLM operator, baselines)
└── baselines/
    └── README.md              ← per-baseline adaptation notes (matches §4.1)
```

## Module map

The code reference implementation, documented in `code/README.md`, contains:

- `des.py` — event-driven simulator (state transitions, energy accounting,
  peak-fatigue tracker; §3.2 of the manuscript).
- `formulation.py` — instance data structures, deterministic benchmark overlays,
  scalarized compromise selection, and tiny exact-validation instance helpers.
- `nsga3.py` — reference-point NSGA-III-style selection, two-part chromosome
  encoding, discrete SBX-style crossover, and polynomial mutation (§3.3).
- `llm_operator.py` — prompt assembly, offline JSON-only LLM-compatible
  inference, JSON parsing, feasibility validation, and discrete-SBX fallback
  (Algorithm 2).
- `heur_da_operator.py` — non-LLM domain-aware crossover used in §4.10.
- `baselines/` — NSGA-II, MOEA/D, RL-MOMA/D, IMOEA/D-RL, LLM4EO adaptations
  against the same DES oracle (see `baselines/README.md`).
- `metrics.py` — HV, IGD, Spacing, Friedman, Holm-Wilcoxon, Cliff's $\delta$.
- `experiments.py` — orchestrates the 30-replication runs across BS-I/BS-II
  and the robustness regimes.

## Configurations

All settings exposed to a reviewer auditing reproducibility are stored as text
files under `configs/`:

- `decoding.yaml` carries the LLM decoding configuration (temperature 0 or 0.3,
  top-p, max tokens, batch sizes, model variants) listed in Table A.2 of the
  manuscript appendix.
- `seeds.json` lists the optimization seeds `1..30`, the worker-overlay seeds
  `101..110`, and the stochastic-regime seeds `201..230` referenced throughout
  §4 of the manuscript.
- `hyperparameters.yaml` carries the NSGA-III parameters tuned in §4.1
  (Table tab:tuning): `N=100`, `p_llm=0.5`, `p_mut=0.1`, `η_c=20`, `η_m=20`,
  reference-point grids `|Z|=66` (small/medium) or `|Z|=105` (large).

## Bundled prompts

`prompts/system.txt`, `prompts/crossover.txt`, and `prompts/mutation.txt` carry
the exact text passed to the LLM at inference time. The placeholders
`<jobs>`, `<machines>`, `<workers>`, `<eligibility>`, `<assignment_p1>`, etc.
are filled by the per-call encoder described in §3.3 of the manuscript.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/experiments.py --instance MK10 --algorithm LLM-NSGA-III --seeds 1..30

# Fast smoke test
python code/experiments.py --instance small --algorithm LLM-NSGA-III --seeds 1..1 --quick
```

<!-- Reproduction bundle for the CAIE submission. -->
