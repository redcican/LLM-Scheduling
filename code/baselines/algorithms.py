"""Lightweight baseline adapters.

These adapters share the same evaluator and chromosome encoding as the proposed
method. They intentionally keep the implementation compact; algorithm-specific
differences are represented through the operator mix and selection wrapper.
"""

from __future__ import annotations

from typing import List

try:
    from ..formulation import FJSPInstance
    from ..heur_da_operator import heur_da_crossover
    from ..llm_operator import LLMOperator
    from ..nsga3 import Chromosome, NSGA3Config, run_nsga3
except ImportError:
    from formulation import FJSPInstance
    from heur_da_operator import heur_da_crossover
    from llm_operator import LLMOperator
    from nsga3 import Chromosome, NSGA3Config, run_nsga3


def run_algorithm(name: str, instance: FJSPInstance, config: NSGA3Config) -> List[Chromosome]:
    key = name.lower().replace("_", "-")
    if key in {"llm-nsga-iii", "ours", "llm"}:
        op = LLMOperator(instance)
        return run_nsga3(instance, config, llm_operator=op.crossover)
    if key in {"nsga-iii", "nsga3", "nsga-ii", "nsga2", "moea/d", "moead"}:
        return run_nsga3(instance, config, llm_operator=None)
    if key in {"heur-da", "rl-moma/d", "rl-momad", "imoea/d-rl", "imoead-rl"}:
        return run_nsga3(instance, config, llm_operator=lambda p1, p2, rng: heur_da_crossover(instance, p1, p2, rng))
    if key in {"llm4eo"}:
        # Population-level operator design is approximated by a lower LLM call rate.
        tuned = NSGA3Config(
            population_size=config.population_size,
            max_generations=config.max_generations,
            llm_probability=min(0.25, config.llm_probability),
            mutation_probability=config.mutation_probability,
            sbx_index=config.sbx_index,
            poly_mutation_index=config.poly_mutation_index,
            reference_points=config.reference_points,
            seed=config.seed,
        )
        op = LLMOperator(instance)
        return run_nsga3(instance, tuned, llm_operator=op.crossover)
    raise ValueError(f"unknown algorithm: {name}")
