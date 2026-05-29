"""Command-line experiment runner for the reference implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

import yaml

try:
    from .baselines import run_algorithm
    from .formulation import generate_bsi_instance, generate_mk_instance
    from .metrics import hypervolume, igd, nondominated, spacing
    from .nsga3 import NSGA3Config, pareto_front
except ImportError:  # Allows `python code/experiments.py`.
    from baselines import run_algorithm
    from formulation import generate_bsi_instance, generate_mk_instance
    from metrics import hypervolume, igd, nondominated, spacing
    from nsga3 import NSGA3Config, pareto_front


def parse_seed_range(text: str) -> List[int]:
    if ".." in text:
        start, end = text.split("..", 1)
        return list(range(int(start), int(end) + 1))
    return [int(x) for x in text.split(",") if x.strip()]


def load_config(root: Path, seed: int, quick: bool) -> NSGA3Config:
    cfg = yaml.safe_load((root / "configs" / "hyperparameters.yaml").read_text())
    alg = cfg["algorithm"]
    return NSGA3Config(
        population_size=20 if quick else int(alg["population_size"]),
        max_generations=10 if quick else int(alg["max_generations"]),
        llm_probability=float(alg["llm_probability"]),
        mutation_probability=float(alg["mutation_probability"]),
        sbx_index=float(alg["sbx_index"]),
        poly_mutation_index=float(alg["poly_mutation_index"]),
        reference_points=int(cfg["reference_points"]["small_medium_instances"]),
        seed=seed,
    )


def make_instance(name: str, seed: int):
    upper = name.upper()
    if upper.startswith("MK"):
        return generate_mk_instance(upper, seed=100 + seed)
    if upper in {"SMALL", "MEDIUM", "LARGE", "S", "M", "L"}:
        return generate_bsi_instance(upper, seed=seed)
    raise ValueError(f"unknown instance: {name}")


def run(args: argparse.Namespace) -> dict:
    root = Path(__file__).resolve().parents[1]
    seeds = parse_seed_range(args.seeds)
    all_fronts = []
    runs = []
    for seed in seeds:
        instance = make_instance(args.instance, seed)
        config = load_config(root, seed, args.quick)
        population = run_algorithm(args.algorithm, instance, config)
        front = pareto_front(population)
        objectives = [c.objectives for c in front]
        all_fronts.extend(objectives)
        runs.append({"seed": seed, "front_size": len(front), "objectives": objectives})
    ref_front = nondominated(all_fronts)
    if not ref_front:
        reference = (1.0, 1.0, 1.0)
    else:
        reference = tuple(max(p[i] for p in ref_front) * 1.1 for i in range(3))
    summary = {
        "instance": args.instance,
        "algorithm": args.algorithm,
        "seeds": seeds,
        "reference": reference,
        "hypervolume": hypervolume(ref_front, reference),
        "igd_self": igd(ref_front, ref_front),
        "spacing": spacing(ref_front),
        "nondominated_size": len(ref_front),
        "runs": runs,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="MK10")
    parser.add_argument("--algorithm", default="LLM-NSGA-III")
    parser.add_argument("--seeds", default="1..3")
    parser.add_argument("--quick", action="store_true", help="Use small population/generation counts for smoke tests.")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    summary = run(args)
    text = json.dumps(summary, indent=2)
    if args.output:
        Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
