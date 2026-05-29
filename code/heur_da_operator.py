"""Deterministic domain-aware crossover used for attribution."""

from __future__ import annotations

import random
from typing import Tuple

try:
    from .formulation import FJSPInstance
    from .nsga3 import Chromosome, repair
except ImportError:
    from formulation import FJSPInstance
    from nsga3 import Chromosome, repair


def heur_da_crossover(instance: FJSPInstance, p1: Chromosome, p2: Chromosome, rng: random.Random) -> Chromosome:
    """Inherit from the parent with the largest normalized objective advantage."""

    if p1.objectives is None or p2.objectives is None:
        dominant = 0
    else:
        denom = [max(abs(p1.objectives[i]), abs(p2.objectives[i]), 1e-9) for i in range(3)]
        gaps = [(p2.objectives[i] - p1.objectives[i]) / denom[i] for i in range(3)]
        dominant = max(range(3), key=lambda i: abs(gaps[i]))
    better_parent = p1 if (p1.objectives or (0, 0, 0))[dominant] <= (p2.objectives or (0, 0, 0))[dominant] else p2
    assignment = {op_id: better_parent.assignment[op_id] for op_id in instance.op_ids}
    seq_parent = p1 if (p1.objectives or (0, 0, 0))[0] <= (p2.objectives or (0, 0, 0))[0] else p2
    sequence = {m: list(seq_parent.sequence.get(m, [])) for m in range(1, instance.machines + 1)}
    return repair(instance, Chromosome(assignment, sequence), rng)
