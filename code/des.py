"""Discrete event evaluator for the worker-aware FJSP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple
import math
import random

try:
    from .formulation import FJSPInstance, OpId
except ImportError:
    from formulation import FJSPInstance, OpId


@dataclass(frozen=True)
class EvaluationResult:
    makespan: float
    energy_kwh: float
    peak_fatigue: float
    starts: Dict[OpId, float]
    finishes: Dict[OpId, float]
    machine_sequence: Dict[int, List[OpId]]
    worker_peak: Dict[int, float]

    @property
    def objectives(self) -> Tuple[float, float, float]:
        return self.makespan, self.energy_kwh, self.peak_fatigue


def _recover(level: float, rate: float, idle_minutes: float) -> float:
    if idle_minutes <= 0:
        return level
    return level * math.exp(-rate * idle_minutes)


def evaluate(
    instance: FJSPInstance,
    assignment: Mapping[OpId, Tuple[int, int]],
    sequence: Mapping[int, List[OpId]],
    *,
    stochastic: bool = False,
    cv: float = 0.15,
    mtbf: float | None = None,
    seed: int | None = None,
) -> EvaluationResult:
    """Decode a chromosome into an active schedule and return three objectives."""

    rng = random.Random(seed)
    op_map = instance.op_index
    remaining = set(instance.op_ids)
    starts: Dict[OpId, float] = {}
    finishes: Dict[OpId, float] = {}
    machine_available = {m: 0.0 for m in range(1, instance.machines + 1)}
    worker_available = {w: 0.0 for w in range(1, instance.workers + 1)}
    worker_fatigue = {w: 0.0 for w in range(1, instance.workers + 1)}
    worker_last_time = {w: 0.0 for w in range(1, instance.workers + 1)}
    worker_peak = {w: 0.0 for w in range(1, instance.workers + 1)}
    machine_last_op: Dict[int, OpId | None] = {m: None for m in range(1, instance.machines + 1)}
    realised_sequence = {m: [] for m in range(1, instance.machines + 1)}

    ordered = []
    seen = set()
    for m in range(1, instance.machines + 1):
        for op_id in sequence.get(m, []):
            if op_id not in seen:
                ordered.append(op_id)
                seen.add(op_id)
    for op_id in instance.op_ids:
        if op_id not in seen:
            ordered.append(op_id)

    guard = 0
    while remaining:
        progressed = False
        guard += 1
        if guard > len(instance.op_ids) ** 2 + 10:
            raise ValueError("could not decode chromosome; precedence/sequence cycle suspected")
        for op_id in list(ordered):
            if op_id not in remaining:
                continue
            pred = instance.predecessor(op_id)
            if pred is not None and pred not in finishes:
                continue
            if op_id not in assignment:
                raise ValueError(f"missing assignment for operation {op_id}")
            op = op_map[op_id]
            machine, worker = assignment[op_id]
            if machine not in op.eligible_machines or worker not in op.eligible_workers:
                raise ValueError(f"ineligible assignment for {op_id}: {(machine, worker)}")
            base_p = op.processing_time[(machine, worker)]
            proc = base_p
            if stochastic:
                proc = max(1.0, rng.gauss(base_p, cv * base_p))
            setup = 0.0 if machine_last_op[machine] is None else op.setup_time.get(machine, 0.0)
            earliest = max(machine_available[machine], worker_available[worker], finishes.get(pred, 0.0))
            start = earliest + setup
            finish = start + proc
            if stochastic and mtbf and mtbf > 0:
                expected_breaks = proc / mtbf
                if rng.random() < min(0.95, expected_breaks):
                    finish += rng.triangular(10.0, 60.0, 30.0)

            idle_worker = start - worker_last_time[worker]
            worker_fatigue[worker] = _recover(
                worker_fatigue[worker], instance.fatigue_recovery[worker], idle_worker
            )
            worker_fatigue[worker] += op.fatigue_rate[worker] * proc
            worker_peak[worker] = max(worker_peak[worker], worker_fatigue[worker])
            worker_last_time[worker] = finish

            starts[op_id] = start
            finishes[op_id] = finish
            machine_available[machine] = finish
            worker_available[worker] = finish
            machine_last_op[machine] = op_id
            realised_sequence[machine].append(op_id)
            remaining.remove(op_id)
            progressed = True
        if not progressed:
            # Relax sequence priority if a machine list blocks a precedence-feasible op.
            ordered = [op_id for op_id in instance.op_ids if op_id in remaining] + ordered

    makespan = max(finishes.values()) if finishes else 0.0
    active = setup_energy = proc_energy = 0.0
    machine_busy = {m: 0.0 for m in range(1, instance.machines + 1)}
    for op_id, start in starts.items():
        op = op_map[op_id]
        machine, worker = assignment[op_id]
        proc = finishes[op_id] - start
        if stochastic:
            proc = max(0.0, proc)
        proc_energy += instance.proc_power[(machine, worker)] * proc / 60.0
        machine_busy[machine] += proc
    for m, ops in realised_sequence.items():
        for pos, op_id in enumerate(ops):
            if pos == 0:
                continue
            setup = op_map[op_id].setup_time.get(m, 0.0)
            setup_energy += instance.setup_power[m] * setup / 60.0
            machine_busy[m] += setup
    idle_energy = sum(
        instance.idle_power[m] * max(0.0, makespan - machine_busy[m]) / 60.0
        for m in range(1, instance.machines + 1)
    )
    active = proc_energy + setup_energy
    return EvaluationResult(
        makespan=makespan,
        energy_kwh=active + idle_energy,
        peak_fatigue=max(worker_peak.values()) if worker_peak else 0.0,
        starts=starts,
        finishes=finishes,
        machine_sequence=realised_sequence,
        worker_peak=worker_peak,
    )
