"""Prompt assembly, JSON validation and offline LLM-compatible operators."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Tuple
import json
import random

try:
    from .formulation import FJSPInstance, OpId
    from .heur_da_operator import heur_da_crossover
    from .nsga3 import Chromosome, repair
except ImportError:
    from formulation import FJSPInstance, OpId
    from heur_da_operator import heur_da_crossover
    from nsga3 import Chromosome, repair


class OfflineLLMClient:
    """Deterministic local stand-in for API/model inference.

    The client returns JSON only, matching the non-thinking mode used in the
    manuscript. It lets reviewers run the full pipeline without credentials.
    """

    def __init__(self, instance: FJSPInstance):
        self.instance = instance

    def generate_child(self, p1: Chromosome, p2: Chromosome, rng: random.Random) -> str:
        child = heur_da_crossover(self.instance, p1, p2, rng)
        return json.dumps(chromosome_to_json(child))


def chromosome_to_json(c: Chromosome) -> Dict[str, object]:
    return {
        "assignment": [[j, i, k, w] for (j, i), (k, w) in sorted(c.assignment.items())],
        "sequence": {str(m): [[j, i] for (j, i) in seq] for m, seq in sorted(c.sequence.items())},
    }


def json_to_chromosome(instance: FJSPInstance, payload: Mapping[str, object]) -> Chromosome:
    assignment = {}
    for row in payload.get("assignment", []):
        j, i, k, w = row
        assignment[(int(j), int(i))] = (int(k), int(w))
    sequence = {m: [] for m in range(1, instance.machines + 1)}
    raw_seq = payload.get("sequence", {})
    if isinstance(raw_seq, Mapping):
        for key, rows in raw_seq.items():
            m = int(key)
            sequence[m] = [(int(row[0]), int(row[1])) for row in rows]
    return Chromosome(assignment, sequence)


def validate(instance: FJSPInstance, c: Chromosome) -> bool:
    if set(c.assignment) != set(instance.op_ids):
        return False
    for op_id, (machine, worker) in c.assignment.items():
        op = instance.op_index.get(op_id)
        if op is None or machine not in op.eligible_machines or worker not in op.eligible_workers:
            return False
    return True


def encode_parent(instance: FJSPInstance, c: Chromosome) -> Dict[str, object]:
    rows = []
    for op_id in instance.op_ids:
        op = instance.op_index[op_id]
        machine, worker = c.assignment[op_id]
        rows.append([op_id[0], op_id[1], machine, worker, op.processing_time[(machine, worker)], op.fatigue_rate[worker]])
    return {"objectives": c.objectives, "assignment": rows, "sequence": chromosome_to_json(c)["sequence"]}


def assemble_prompt(instance: FJSPInstance, p1: Chromosome, p2: Chromosome, prompt_dir: Path | None = None) -> str:
    root = prompt_dir or Path(__file__).resolve().parents[1] / "prompts"
    system = (root / "system.txt").read_text()
    template = (root / "crossover.txt").read_text()
    eligibility = {
        str(op.op_id): {"machines": op.eligible_machines, "workers": op.eligible_workers}
        for op in instance.operations
    }
    replacements = {
        "<jobs>": str(instance.jobs),
        "<machines>": str(instance.machines),
        "<workers>": str(instance.workers),
        "<num_operations>": str(len(instance.op_ids)),
        "<eligibility>": json.dumps(eligibility),
        "<parent_1_objectives>": json.dumps(p1.objectives),
        "<parent_1_assignment>": json.dumps(encode_parent(instance, p1)["assignment"]),
        "<parent_1_sequence>": json.dumps(encode_parent(instance, p1)["sequence"]),
        "<parent_2_objectives>": json.dumps(p2.objectives),
        "<parent_2_assignment>": json.dumps(encode_parent(instance, p2)["assignment"]),
        "<parent_2_sequence>": json.dumps(encode_parent(instance, p2)["sequence"]),
    }
    for old, new in replacements.items():
        template = template.replace(old, new)
    return system + "\n\n" + template


class LLMOperator:
    def __init__(self, instance: FJSPInstance, client: OfflineLLMClient | None = None):
        self.instance = instance
        self.client = client or OfflineLLMClient(instance)
        self.calls = 0
        self.fallbacks = 0

    def crossover(self, p1: Chromosome, p2: Chromosome, rng: random.Random) -> Chromosome | None:
        self.calls += 1
        try:
            raw = self.client.generate_child(p1, p2, rng)
            child = json_to_chromosome(self.instance, json.loads(raw))
            child = repair(self.instance, child, rng)
            if validate(self.instance, child):
                return child
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
        self.fallbacks += 1
        return None

    @property
    def fallback_rate(self) -> float:
        return 0.0 if self.calls == 0 else self.fallbacks / self.calls
