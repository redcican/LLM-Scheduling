"""NSGA-III style evolutionary search for the worker-aware FJSP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Sequence, Tuple
import random

try:
    from .des import evaluate
    from .formulation import FJSPInstance, OpId
    from .metrics import dominates, nondominated
except ImportError:
    from des import evaluate
    from formulation import FJSPInstance, OpId
    from metrics import dominates, nondominated


@dataclass
class Chromosome:
    assignment: Dict[OpId, Tuple[int, int]]
    sequence: Dict[int, List[OpId]]
    objectives: Tuple[float, float, float] | None = None

    def copy(self) -> "Chromosome":
        return Chromosome(
            assignment=dict(self.assignment),
            sequence={m: list(seq) for m, seq in self.sequence.items()},
            objectives=None if self.objectives is None else tuple(self.objectives),
        )


@dataclass(frozen=True)
class NSGA3Config:
    population_size: int = 100
    max_generations: int = 500
    llm_probability: float = 0.5
    mutation_probability: float = 0.1
    sbx_index: float = 20.0
    poly_mutation_index: float = 20.0
    reference_points: int = 66
    seed: int = 1


def random_chromosome(instance: FJSPInstance, rng: random.Random) -> Chromosome:
    assignment = {op_id: instance.eligible_assignment(op_id, rng) for op_id in instance.op_ids}
    sequence = {m: [] for m in range(1, instance.machines + 1)}
    shuffled = list(instance.op_ids)
    rng.shuffle(shuffled)
    for op_id in shuffled:
        machine, _ = assignment[op_id]
        sequence[machine].append(op_id)
    return Chromosome(assignment, sequence)


def repair(instance: FJSPInstance, child: Chromosome, rng: random.Random) -> Chromosome:
    assignment: Dict[OpId, Tuple[int, int]] = {}
    for op_id in instance.op_ids:
        op = instance.op_index[op_id]
        machine, worker = child.assignment.get(op_id, instance.eligible_assignment(op_id, rng))
        if machine not in op.eligible_machines:
            machine = rng.choice(op.eligible_machines)
        if worker not in op.eligible_workers:
            worker = rng.choice(op.eligible_workers)
        assignment[op_id] = (machine, worker)
    sequence = {m: [] for m in range(1, instance.machines + 1)}
    seen = set()
    for m in range(1, instance.machines + 1):
        for op_id in child.sequence.get(m, []):
            if op_id in assignment and op_id not in seen and assignment[op_id][0] == m:
                sequence[m].append(op_id)
                seen.add(op_id)
    rest = [op_id for op_id in instance.op_ids if op_id not in seen]
    rng.shuffle(rest)
    for op_id in rest:
        sequence[assignment[op_id][0]].append(op_id)
    return Chromosome(assignment, sequence)


def discrete_sbx(instance: FJSPInstance, p1: Chromosome, p2: Chromosome, rng: random.Random) -> Chromosome:
    assignment = {}
    for op_id in instance.op_ids:
        assignment[op_id] = (p1.assignment if rng.random() < 0.5 else p2.assignment)[op_id]
    sequence = {m: [] for m in range(1, instance.machines + 1)}
    for m in range(1, instance.machines + 1):
        a = [op for op in p1.sequence.get(m, []) if assignment.get(op, (None, None))[0] == m]
        b = [op for op in p2.sequence.get(m, []) if assignment.get(op, (None, None))[0] == m]
        picked = []
        for op in a + b:
            if op not in picked and rng.random() < 0.65:
                picked.append(op)
        for op_id, (machine, _) in assignment.items():
            if machine == m and op_id not in picked:
                picked.append(op_id)
        sequence[m] = picked
    return repair(instance, Chromosome(assignment, sequence), rng)


def polynomial_mutation(instance: FJSPInstance, c: Chromosome, rng: random.Random, probability: float) -> Chromosome:
    child = c.copy()
    for op_id in instance.op_ids:
        if rng.random() < probability / max(1, len(instance.op_ids)):
            child.assignment[op_id] = instance.eligible_assignment(op_id, rng)
    for m in range(1, instance.machines + 1):
        seq = child.sequence.get(m, [])
        if len(seq) >= 2 and rng.random() < probability:
            i = rng.randrange(len(seq) - 1)
            seq[i], seq[i + 1] = seq[i + 1], seq[i]
    return repair(instance, child, rng)


def assign_objectives(instance: FJSPInstance, c: Chromosome, stochastic: bool = False, seed: int | None = None) -> Chromosome:
    result = evaluate(instance, c.assignment, c.sequence, stochastic=stochastic, seed=seed)
    c.objectives = result.objectives
    c.sequence = result.machine_sequence
    return c


def fast_nondominated_sort(population: Sequence[Chromosome]) -> List[List[Chromosome]]:
    remaining = list(population)
    fronts: List[List[Chromosome]] = []
    while remaining:
        front = []
        for c in remaining:
            if not any(d is not c and dominates(d.objectives, c.objectives) for d in remaining):
                front.append(c)
        fronts.append(front)
        remaining = [c for c in remaining if c not in front]
    return fronts


def crowding_distance(front: Sequence[Chromosome]) -> Dict[int, float]:
    if not front:
        return {}
    dist = {id(c): 0.0 for c in front}
    m = len(front[0].objectives)
    for k in range(m):
        ordered = sorted(front, key=lambda c: c.objectives[k])
        dist[id(ordered[0])] = dist[id(ordered[-1])] = float("inf")
        low, high = ordered[0].objectives[k], ordered[-1].objectives[k]
        if high <= low:
            continue
        for i in range(1, len(ordered) - 1):
            dist[id(ordered[i])] += (ordered[i + 1].objectives[k] - ordered[i - 1].objectives[k]) / (high - low)
    return dist


def select_next(population: Sequence[Chromosome], size: int) -> List[Chromosome]:
    fronts = fast_nondominated_sort(population)
    selected: List[Chromosome] = []
    for front in fronts:
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            distance = crowding_distance(front)
            selected.extend(sorted(front, key=lambda c: distance[id(c)], reverse=True)[: size - len(selected)])
            break
    return selected


def tournament(population: Sequence[Chromosome], rng: random.Random) -> Chromosome:
    a, b = rng.sample(list(population), 2)
    if dominates(a.objectives, b.objectives):
        return a
    if dominates(b.objectives, a.objectives):
        return b
    return a if sum(a.objectives) < sum(b.objectives) else b


def run_nsga3(
    instance: FJSPInstance,
    config: NSGA3Config,
    *,
    llm_operator: Callable[[Chromosome, Chromosome, random.Random], Chromosome | None] | None = None,
    stochastic: bool = False,
) -> List[Chromosome]:
    rng = random.Random(config.seed)
    population = [assign_objectives(instance, random_chromosome(instance, rng), stochastic, config.seed) for _ in range(config.population_size)]
    for gen in range(config.max_generations):
        offspring: List[Chromosome] = []
        while len(offspring) < config.population_size:
            p1 = tournament(population, rng)
            p2 = tournament(population, rng)
            child = None
            if llm_operator and rng.random() < config.llm_probability:
                child = llm_operator(p1, p2, rng)
            if child is None:
                child = discrete_sbx(instance, p1, p2, rng)
            child = polynomial_mutation(instance, child, rng, config.mutation_probability)
            offspring.append(assign_objectives(instance, child, stochastic, config.seed + gen + len(offspring)))
        population = select_next(population + offspring, config.population_size)
    return population


def pareto_front(population: Sequence[Chromosome]) -> List[Chromosome]:
    nd = set(nondominated(c.objectives for c in population))
    return [c for c in population if c.objectives in nd]
