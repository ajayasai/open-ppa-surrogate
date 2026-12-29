"""Hardware-aware evaluation metrics for PPA surrogate models and early DSE screening."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from open_ppa.data.dataset import TARGET_NAMES


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Mean Absolute Percentage Error (returned in percent, e.g., 8.5 means 8.5%)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = np.maximum(np.abs(yt), eps)
    return float(np.mean(np.abs(yt - yp) / denom) * 100.0)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute tie-aware average ranks in pure NumPy (no SciPy required)."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    n = x.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation coefficient (crucial for early DSE architecture ranking)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size < 2:
        return 1.0
    rt = _average_ranks(yt)
    rp = _average_ranks(yp)
    rt_c = rt - np.mean(rt)
    rp_c = rp - np.mean(rp)
    denom = float(np.sqrt(np.sum(rt_c ** 2) * np.sum(rp_c ** 2)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(rt_c * rp_c) / denom)


def top_k_recall(y_true: np.ndarray, y_pred: np.ndarray, k: int = 5, lower_is_better: bool = True) -> float:
    """Fraction of true Top-K best designs captured within the surrogate's Top-K picks.

    Directly measures whether a BoltChip-style early screen keeps the real winners before
    running expensive OpenROAD place-and-route.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = yt.size
    if n == 0:
        return 0.0
    k_eff = min(max(int(k), 1), n)
    sign = 1.0 if lower_is_better else -1.0
    true_top = set(np.argsort(sign * yt)[:k_eff].tolist())
    pred_top = set(np.argsort(sign * yp)[:k_eff].tolist())
    return len(true_top & pred_top) / float(k_eff)


def evaluate_ppa_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str] = TARGET_NAMES,
    top_k: int = 5,
) -> dict[str, dict[str, float]]:
    """Compute per-target R^2, MAE, MAPE (%), Spearman rho, and Top-K recall."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
        yp = yp[:, None]

    report: dict[str, dict[str, float]] = {}
    for col, name in enumerate(target_names):
        report[name] = {
            "r2": round(r2_score(yt[:, col], yp[:, col]), 4),
            "mae": round(mae(yt[:, col], yp[:, col]), 4),
            "mape_pct": round(mape(yt[:, col], yp[:, col]), 2),
            "spearman_rho": round(spearman_rank_corr(yt[:, col], yp[:, col]), 4),
            f"top{top_k}_recall": round(top_k_recall(yt[:, col], yp[:, col], k=top_k), 4),
        }
    return report
