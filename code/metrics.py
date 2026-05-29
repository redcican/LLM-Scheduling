"""Quality indicators and statistical helpers."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple
import math

Vector = Tuple[float, ...]


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def nondominated(points: Iterable[Sequence[float]]) -> List[Vector]:
    pts = [tuple(map(float, p)) for p in points]
    out = []
    for i, p in enumerate(pts):
        if not any(i != j and dominates(q, p) for j, q in enumerate(pts)):
            out.append(p)
    return out


def hypervolume_2d(points: Iterable[Sequence[float]], reference: Sequence[float]) -> float:
    front = sorted(nondominated(points), key=lambda p: p[0])
    hv = 0.0
    last_y = reference[1]
    for x, y, *_ in front:
        width = max(0.0, reference[0] - x)
        height = max(0.0, last_y - y)
        hv += width * height
        last_y = min(last_y, y)
    return hv


def hypervolume(points: Iterable[Sequence[float]], reference: Sequence[float]) -> float:
    """Exact 2D HV and sliced 3D minimization HV."""

    front = nondominated(points)
    if not front:
        return 0.0
    if len(reference) == 2:
        return hypervolume_2d(front, reference)
    if len(reference) != 3:
        raise ValueError("hypervolume supports 2D or 3D points")
    front = sorted(front, key=lambda p: p[2], reverse=True)
    hv = 0.0
    last_z = reference[2]
    for p in front:
        z = p[2]
        height = max(0.0, last_z - z)
        slice_points = [q[:2] for q in front if q[2] <= z]
        hv += hypervolume_2d(slice_points, reference[:2]) * height
        last_z = min(last_z, z)
    return hv


def igd(approx: Iterable[Sequence[float]], reference_front: Iterable[Sequence[float]]) -> float:
    approx_pts = [tuple(p) for p in approx]
    ref_pts = [tuple(p) for p in reference_front]
    if not approx_pts or not ref_pts:
        return math.inf
    total = 0.0
    for r in ref_pts:
        total += min(math.dist(r, a) for a in approx_pts)
    return total / len(ref_pts)


def spacing(points: Iterable[Sequence[float]]) -> float:
    pts = [tuple(p) for p in points]
    if len(pts) < 3:
        return 0.0
    nearest = []
    for i, p in enumerate(pts):
        nearest.append(min(math.dist(p, q) for j, q in enumerate(pts) if i != j))
    mean = sum(nearest) / len(nearest)
    return math.sqrt(sum((d - mean) ** 2 for d in nearest) / (len(nearest) - 1))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    gt = lt = 0
    for x in a:
        for y in b:
            gt += x > y
            lt += x < y
    return (gt - lt) / (len(a) * len(b))


def _rank(values: Sequence[float]) -> List[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg
        i = j
    return ranks


def wilcoxon_rank_sum(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Return Mann-Whitney/Wilcoxon rank-sum U and a normal-approximation p-value."""

    if not a or not b:
        return 0.0, 1.0
    n1, n2 = len(a), len(b)
    values = list(map(float, a)) + list(map(float, b))
    ranks = _rank(values)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mean = n1 * n2 / 2.0
    variance = n1 * n2 * (n1 + n2 + 1) / 12.0
    if variance <= 0:
        return u1, 1.0
    z = (u1 - mean) / math.sqrt(variance)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return u1, min(1.0, max(0.0, p))


def friedman_statistic(matrix: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """Return Friedman chi-square statistic and Iman-Davenport F approximation."""

    rows = [list(map(float, row)) for row in matrix if row]
    if len(rows) < 2 or len(rows[0]) < 2:
        return 0.0, 0.0
    k = len(rows[0])
    if any(len(row) != k for row in rows):
        raise ValueError("all Friedman rows must have the same number of algorithms")
    n = len(rows)
    rank_sums = [0.0] * k
    for row in rows:
        for idx, rank in enumerate(_rank(row)):
            rank_sums[idx] += rank
    chi2 = (12.0 / (n * k * (k + 1))) * sum(r ** 2 for r in rank_sums) - 3 * n * (k + 1)
    denom = n * (k - 1) - chi2
    f_value = 0.0 if denom <= 0 else ((n - 1) * chi2) / denom
    return chi2, f_value


def nemenyi_critical_difference(k: int, n: int, q_alpha: float = 2.569) -> float:
    """Critical difference for average-rank plots; q_alpha defaults to alpha=.05, k≈5."""

    if k <= 1 or n <= 0:
        return 0.0
    return q_alpha * math.sqrt(k * (k + 1) / (6.0 * n))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    prev = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        prev = max(prev, val)
        adjusted[idx] = prev
    return adjusted
