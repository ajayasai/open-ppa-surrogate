"""Multi-objective PPA Pareto frontier extraction and scalarized ranking."""

from __future__ import annotations

from typing import Optional

import numpy as np


def pareto_front_mask(objectives: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated (Pareto-optimal) rows (minimization on all columns).

    Row `i` is dominated if another row `j` is <= on all objectives and strictly < on at least one.
    """
    pts = np.asarray(objectives, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Any point j that dominates i?
        le_all = np.all(pts <= pts[i], axis=1)
        lt_any = np.any(pts < pts[i], axis=1)
        if np.any(le_all & lt_any):
            is_pareto[i] = False
    return is_pareto


def rank_candidates_utopia(
    objectives: np.ndarray,
    weights: tuple[float, ...] = (0.35, 0.40, 0.25),
    max_constraints: Optional[tuple[Optional[float], ...]] = None,
) -> np.ndarray:
    """Rank candidates by weighted Euclidean distance to normalized Utopia point (0, 0, 0).

    Candidates violating any hard `max_constraints` (e.g., `arrival_time_ns > clock_period_ns`)
    receive a heavy feasibility penalty so timing-clean designs rank first.
    Returns indices sorted from best (lowest score) to worst.
    """
    pts = np.asarray(objectives, dtype=np.float64)
    n, d = pts.shape
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    w = np.asarray(weights, dtype=np.float64)
    if w.size != d:
        w = np.ones(d, dtype=np.float64) / float(d)
    w = w / np.sum(w)

    mins = np.min(pts, axis=0)
    span = np.max(pts, axis=0) - mins
    span = np.where(span < 1e-12, 1.0, span)
    norm_pts = (pts - mins) / span

    dist = np.sqrt(np.sum(w * (norm_pts ** 2), axis=1))

    if max_constraints is not None:
        penalty = np.zeros(n, dtype=np.float64)
        for col, limit in enumerate(max_constraints):
            if limit is not None:
                violation = np.maximum(pts[:, col] - float(limit), 0.0)
                penalty += np.where(violation > 0.0, 10.0 + violation / span[col], 0.0)
        dist = dist + penalty

    return np.argsort(dist, kind="mergesort")
