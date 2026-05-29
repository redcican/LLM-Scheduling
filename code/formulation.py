"""Problem data structures and deterministic benchmark overlays.

The original Brandimarte/Kacem processing-time files are not bundled in this
repository. These helpers provide reproducible, shape-compatible instances for
code review, integration testing, and prompt/evaluator audits. Users can replace
the generated instances with parsed benchmark data while keeping the same
interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple
import math
import random

OpId = Tuple[int, int]


@dataclass(frozen=True)
class Operation:
    """Single job operation with eligible machines/workers and processing data."""

    job: int
    index: int
    eligible_machines: Tuple[int, ...]
    eligible_workers: Tuple[int, ...]
    processing_time: Mapping[Tuple[int, int], float]
    fatigue_rate: Mapping[int, float]
    setup_time: Mapping[int, float]

    @property
    def op_id(self) -> OpId:
        return (self.job, self.index)


@dataclass
class FJSPInstance:
    """Flexible job-shop instance with worker, energy, setup and fatigue data."""

    name: str
    jobs: int
    machines: int
    workers: int
    operations_by_job: Dict[int, List[Operation]]
    proc_power: Dict[Tuple[int, int], float]
    idle_power: Dict[int, float]
    setup_power: Dict[int, float]
    fatigue_recovery: Dict[int, float]
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def operations(self) -> List[Operation]:
        return [op for j in range(1, self.jobs + 1) for op in self.operations_by_job[j]]

    @property
    def op_ids(self) -> List[OpId]:
        return [op.op_id for op in self.operations]

    @property
    def op_index(self) -> Dict[OpId, Operation]:
        return {op.op_id: op for op in self.operations}

    def predecessor(self, op_id: OpId) -> OpId | None:
        job, idx = op_id
        return None if idx == 1 else (job, idx - 1)

    def successor(self, op_id: OpId) -> OpId | None:
        job, idx = op_id
        if idx >= len(self.operations_by_job[job]):
            return None
        return (job, idx + 1)

    def eligible_assignment(self, op_id: OpId, rng: random.Random) -> Tuple[int, int]:
        op = self.op_index[op_id]
        return rng.choice(op.eligible_machines), rng.choice(op.eligible_workers)


def recovery_constants(workers: int) -> Dict[int, float]:
    """Deterministic lambda_l rule used in the manuscript."""

    if workers <= 1:
        return {1: 0.02}
    return {w: 0.02 + 0.03 * (w - 1) / (workers - 1) for w in range(1, workers + 1)}


def _rula_rate(rng: random.Random) -> float:
    return rng.choice((0.10, 0.15, 0.20, 0.25))


def _make_instance(
    name: str,
    jobs: int,
    machines: int,
    workers: int,
    ops_per_job: Sequence[int],
    seed: int,
) -> FJSPInstance:
    rng = random.Random(seed)
    operations_by_job: Dict[int, List[Operation]] = {}
    proc_power = {(m, w): rng.uniform(4.0, 12.0) for m in range(1, machines + 1) for w in range(1, workers + 1)}
    idle_power = {m: rng.uniform(1.0, 2.0) for m in range(1, machines + 1)}
    setup_power = {m: rng.uniform(2.0, 4.0) for m in range(1, machines + 1)}

    for job in range(1, jobs + 1):
        operations_by_job[job] = []
        for idx in range(1, ops_per_job[job - 1] + 1):
            m_count = min(machines, max(2, math.ceil(machines / 3)))
            w_count = min(workers, 3)
            eligible_m = tuple(sorted(rng.sample(range(1, machines + 1), m_count)))
            eligible_w = tuple(sorted(rng.sample(range(1, workers + 1), w_count)))
            base = rng.uniform(8.0, 45.0)
            proc = {}
            fatigue = {}
            for w in eligible_w:
                fatigue[w] = _rula_rate(rng)
            for m in eligible_m:
                for w in eligible_w:
                    skill = 0.90 + 0.08 * ((w - 1) % max(1, workers))
                    machine_factor = 0.85 + 0.03 * ((m - 1) % max(1, machines))
                    proc[(m, w)] = max(1.0, base * machine_factor / skill + rng.uniform(-2.0, 2.0))
            setup = {m: rng.uniform(1.0, 6.0) for m in eligible_m}
            operations_by_job[job].append(
                Operation(
                    job=job,
                    index=idx,
                    eligible_machines=eligible_m,
                    eligible_workers=eligible_w,
                    processing_time=proc,
                    fatigue_rate=fatigue,
                    setup_time=setup,
                )
            )

    return FJSPInstance(
        name=name,
        jobs=jobs,
        machines=machines,
        workers=workers,
        operations_by_job=operations_by_job,
        proc_power=proc_power,
        idle_power=idle_power,
        setup_power=setup_power,
        fatigue_recovery=recovery_constants(workers),
        metadata={"seed": seed, "provenance": "deterministic synthetic overlay"},
    )


def generate_bsi_instance(scale: str = "medium", seed: int = 1) -> FJSPInstance:
    """Generate BS-I-like Kacem shape instances."""

    scale = scale.lower()
    if scale in {"small", "s"}:
        return _make_instance("BS-I-Small", 6, 6, 3, [3] * 6, seed)
    if scale in {"medium", "m"}:
        return _make_instance("BS-I-Medium", 10, 10, 5, [4] * 10, seed)
    if scale in {"large", "l"}:
        return _make_instance("BS-I-Large", 20, 15, 8, [5] * 20, seed)
    raise ValueError(f"unknown BS-I scale: {scale}")


_MK_SHAPES = {
    "MK01": (10, 6, 6),
    "MK02": (10, 6, 6),
    "MK03": (15, 8, 5),
    "MK04": (15, 8, 5),
    "MK05": (15, 4, 5),
    "MK06": (15, 8, 6),
    "MK07": (20, 5, 5),
    "MK08": (20, 10, 8),
    "MK09": (20, 10, 8),
    "MK10": (20, 15, 8),
}


def generate_mk_instance(name: str = "MK10", seed: int = 101) -> FJSPInstance:
    """Generate a Brandimarte MK-shaped instance with synthetic worker overlays."""

    key = name.upper()
    if key not in _MK_SHAPES:
        raise ValueError(f"unknown MK instance: {name}")
    jobs, machines, workers = _MK_SHAPES[key]
    rng = random.Random(seed)
    ops_per_job = [rng.randint(4, 12) for _ in range(jobs)]
    if key == "MK10":
        ops_per_job = [12] * 20
    return _make_instance(key, jobs, machines, workers, ops_per_job, seed)


def weighted_sum(objectives: Sequence[float], weights: Sequence[float]) -> float:
    """Scalarized objective used for compromise selection and sensitivity checks."""

    return sum(float(w) * float(v) for w, v in zip(weights, objectives))


def tiny_exact_instance(seed: int = 7) -> FJSPInstance:
    """Small instance suitable for exhaustive validation examples."""

    return _make_instance("Tiny-Exact", 3, 3, 2, [3, 3, 3], seed)
