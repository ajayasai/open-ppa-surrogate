"""BoltChip-style Two-Tier Early DSE Funnel with Active-Learning Surrogate Recalibration.

Tier 1 (Milliseconds): Screen 10x-100x candidate RTL microarchitectures via SOG + Surrogate.
Selection:             Combine Pareto-optimal winners (exploitation) + high-uncertainty near-
                       frontier candidates (exploration).
Tier 2 (Minutes):      Validate ONLY the top-K selected winners on ground-truth EDA oracle,
                       measure real speedup & ranking accuracy, and feed results back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence

import numpy as np

from open_ppa.data.dataset import PPADatasetSample
from open_ppa.dse.pareto import pareto_front_mask, rank_candidates_utopia


class SurrogatePredictor(Protocol):
    def predict(self, samples: Sequence[PPADatasetSample]) -> tuple[np.ndarray, np.ndarray]:
        ...


@dataclass
class CandidateScore:
    design_id: str
    pred_area_um2: float
    pred_arrival_ns: float
    pred_power_mw: float
    uncertainty_norm: float
    is_pred_pareto: bool
    selected_for_eda: bool
    selection_reason: str = ""
    true_area_um2: Optional[float] = None
    true_arrival_ns: Optional[float] = None
    true_power_mw: Optional[float] = None


@dataclass
class DSERoundSummary:
    total_candidates_screened: int
    eda_runs_executed: int
    screening_compression_x: float
    pred_pareto_count: int
    candidates: list[CandidateScore] = field(default_factory=list)


class EnsembleSurrogate:
    """Blends predictions from multiple surrogates (e.g., GBDT + GNN) with optional per-target weights.

    `weights` may be either:
    - 1D sequence of length M (shared across all PPA targets), OR
    - 2D array of shape [M, D] (distinct blend weights per target, e.g., GBDT-heavy for Area/Power
      and GNN-heavy for Arrival Time), which can be fitted automatically via `fit_weights(val_samples)`.
    """

    def __init__(
        self,
        models: Sequence[SurrogatePredictor],
        weights: Optional[Sequence[float] | np.ndarray] = None,
    ) -> None:
        if not models:
            raise ValueError("EnsembleSurrogate requires at least one model.")
        self.models = list(models)
        if weights is None:
            w = np.ones(len(self.models), dtype=np.float64) / len(self.models)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.ndim == 1:
                w = w / np.sum(w)
            elif w.ndim == 2:
                w = w / np.maximum(np.sum(w, axis=0, keepdims=True), 1e-12)
            else:
                raise ValueError("weights must be 1D [M] or 2D [M, D].")
        self.weights = w

    def fit_weights(
        self,
        val_samples: Sequence[PPADatasetSample],
        grid_steps: int = 21,
    ) -> "EnsembleSurrogate":
        """Learn optimal per-target convex blend weights [M, D] on validation log1p error."""
        if not val_samples or len(self.models) < 2:
            return self
        y_val = np.stack([s.targets for s in val_samples], axis=0).astype(np.float64)
        y_log = np.log1p(np.maximum(y_val, 0.0))

        preds_list = [np.asarray(m.predict(val_samples)[0], dtype=np.float64) for m in self.models]
        preds_log = np.stack([np.log1p(np.maximum(p, 0.0)) for p in preds_list], axis=0)  # [M, N, D]
        m_cnt, _, d_cnt = preds_log.shape
        best_w = np.full((m_cnt, d_cnt), 1.0 / m_cnt, dtype=np.float64)

        if m_cnt == 2:
            alphas = np.linspace(0.0, 1.0, grid_steps)
            for col in range(d_cnt):
                best_loss = float("inf")
                for a in alphas:
                    blend = a * preds_log[0, :, col] + (1.0 - a) * preds_log[1, :, col]
                    loss = float(np.mean((blend - y_log[:, col]) ** 2))
                    if loss < best_loss:
                        best_loss = loss
                        best_w[:, col] = [a, 1.0 - a]
        else:
            # Non-negative least squares via projected ridge + simplex normalization
            for col in range(d_cnt):
                A = preds_log[:, :, col].T  # [N, M]
                b = y_log[:, col]
                w_raw = np.linalg.lstsq(A, b, rcond=None)[0]
                w_pos = np.maximum(w_raw, 0.0)
                if np.sum(w_pos) <= 1e-8:
                    w_pos = np.ones(m_cnt, dtype=np.float64)
                best_w[:, col] = w_pos / np.sum(w_pos)

        self.weights = best_w
        return self

    def predict(self, samples: Sequence[PPADatasetSample]) -> tuple[np.ndarray, np.ndarray]:
        means, stds = [], []
        for m in self.models:
            mu, sd = m.predict(samples)
            means.append(mu)
            stds.append(sd)

        mean_stack = np.stack(means, axis=0).astype(np.float64)  # [M, N, D]
        std_stack = np.stack(stds, axis=0).astype(np.float64)
        if self.weights.ndim == 1:
            w = self.weights[:, None, None]
        else:
            w = self.weights[:, None, :]  # [M, 1, D]

        # Blend in log1p space (consistent with fit_weights and immune to single-model OOD spikes)
        log_stack = np.log1p(np.maximum(mean_stack, 0.0))
        ens_mean = np.maximum(np.expm1(np.sum(w * log_stack, axis=0)), 0.0)
        # Law of total variance: within-model variance + between-model disagreement
        var_within = np.sum(w * (std_stack ** 2), axis=0)
        var_between = np.sum(w * ((mean_stack - ens_mean[None, :, :]) ** 2), axis=0)
        ens_std = np.sqrt(np.maximum(var_within + var_between, 0.0))
        return ens_mean.astype(np.float32), ens_std.astype(np.float32)


class TwoTierDSEExplorer:
    """Executes fast surrogate screening followed by selective ground-truth EDA validation."""

    def __init__(
        self,
        surrogate: SurrogatePredictor,
        ppa_weights: tuple[float, float, float] = (0.35, 0.40, 0.25),
        exploration_ratio: float = 0.25,
    ) -> None:
        self.surrogate = surrogate
        self.ppa_weights = ppa_weights
        self.exploration_ratio = float(np.clip(exploration_ratio, 0.0, 0.8))

    def screen_and_select(
        self,
        candidates: Sequence[PPADatasetSample],
        eda_budget_k: int = 8,
        max_arrival_ns: Optional[float] = None,
        oracle_fn: Optional[Callable[[PPADatasetSample], np.ndarray]] = None,
    ) -> DSERoundSummary:
        """Screen all candidates with surrogate and validate top-K picks with optional oracle."""
        n = len(candidates)
        if n == 0:
            return DSERoundSummary(0, 0, 0.0, 0, [])

        preds, stds = self.surrogate.predict(candidates)  # [N, 3]
        p_mask = pareto_front_mask(preds)

        # Normalize uncertainty per target so Area/Timing/Power contribute equally
        scale = np.maximum(np.mean(np.abs(preds), axis=0), 1e-6)
        unc_norm = np.mean(stds / scale[None, :], axis=1)

        constraints = (None, max_arrival_ns, None) if max_arrival_ns is not None else None
        utopia_order = rank_candidates_utopia(preds, weights=self.ppa_weights, max_constraints=constraints)

        k_eff = min(max(int(eda_budget_k), 1), n)
        k_explore = min(int(round(k_eff * self.exploration_ratio)), max(k_eff - 1, 0))
        k_exploit = k_eff - k_explore

        selected_indices: list[int] = []
        reasons: dict[int, str] = {}

        # 1. Exploitation: top Pareto-front candidates first (ordered by Utopia rank)
        pareto_ranked = [int(i) for i in utopia_order if p_mask[i]]
        for idx in pareto_ranked[:k_exploit]:
            selected_indices.append(idx)
            reasons[idx] = "pareto_exploit"

        # Backfill exploitation quota with best non-Pareto utopia ranks if Pareto front < k_exploit
        if len(selected_indices) < k_exploit:
            for idx in utopia_order.tolist():
                if idx not in reasons:
                    selected_indices.append(int(idx))
                    reasons[int(idx)] = "utopia_exploit"
                    if len(selected_indices) >= k_exploit:
                        break

        # 2. Exploration (Active Learning): highest epistemic uncertainty among top 50% utopia pool
        top_half_pool = set(utopia_order[: max(n // 2, k_eff)].tolist())
        unc_order = np.argsort(-unc_norm)
        for idx in unc_order.tolist():
            if len(selected_indices) >= k_eff:
                break
            if idx not in reasons and idx in top_half_pool:
                selected_indices.append(int(idx))
                reasons[int(idx)] = "uncertainty_explore"

        # Fill any remaining budget
        for idx in utopia_order.tolist():
            if len(selected_indices) >= k_eff:
                break
            if idx not in reasons:
                selected_indices.append(int(idx))
                reasons[int(idx)] = "utopia_fill"

        selected_set = set(selected_indices)

        # Tier 2: Run ground-truth oracle ONLY on selected_indices
        oracle_results: dict[int, np.ndarray] = {}
        if oracle_fn is not None:
            for idx in selected_indices:
                oracle_results[idx] = np.asarray(oracle_fn(candidates[idx]), dtype=np.float32)

        scores: list[CandidateScore] = []
        for i, sample in enumerate(candidates):
            true_vals = oracle_results.get(i)
            scores.append(
                CandidateScore(
                    design_id=sample.design_id,
                    pred_area_um2=float(preds[i, 0]),
                    pred_arrival_ns=float(preds[i, 1]),
                    pred_power_mw=float(preds[i, 2]),
                    uncertainty_norm=float(unc_norm[i]),
                    is_pred_pareto=bool(p_mask[i]),
                    selected_for_eda=(i in selected_set),
                    selection_reason=reasons.get(i, ""),
                    true_area_um2=float(true_vals[0]) if true_vals is not None else None,
                    true_arrival_ns=float(true_vals[1]) if true_vals is not None else None,
                    true_power_mw=float(true_vals[2]) if true_vals is not None else None,
                )
            )

        eda_runs = len(oracle_results) if oracle_fn is not None else len(selected_set)
        compression = n / float(max(eda_runs, 1))
        return DSERoundSummary(
            total_candidates_screened=n,
            eda_runs_executed=eda_runs,
            screening_compression_x=round(compression, 2),
            pred_pareto_count=int(np.sum(p_mask)),
            candidates=scores,
        )
