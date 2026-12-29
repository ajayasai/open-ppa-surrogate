"""Unified dataset representation, target scaling, and leak-free source-grouped splits."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from open_ppa.sog.graph_builder import SOGGraph

TARGET_NAMES: tuple[str, ...] = ("area_um2", "arrival_time_ns", "total_power_mw")


@dataclass
class PPADatasetSample:
    """One paired (SOG graph + global features -> ground-truth PPA vector) example."""

    design_id: str
    source_group: str
    sog: SOGGraph
    global_features: np.ndarray     # shape [56], float32
    targets: np.ndarray             # shape [3]: [area_um2, arrival_time_ns, total_power_mw], float32
    clock_period_ns: float = 5.0
    wns_ns: float = 0.0
    # Optional RTL-Timer dense endpoint timing profile: [p50, p75, p90, max] arrival times (ns)
    endpoint_at_quantiles: np.ndarray | None = None


class PPATargetScaler:
    """Log1p + Z-score scaler for strictly positive multi-scale PPA targets (Area, AT, Power).

    Hardware PPA spans 4+ orders of magnitude across modules (e.g., 50 um^2 vs 500,000 um^2).
    Training in log1p-standardized space prevents large designs from dominating L2 gradients
    and dramatically improves relative percentage error (MAPE) and rank correlation.
    """

    def __init__(self, log_transform: bool = True) -> None:
        self.log_transform = log_transform
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> "PPATargetScaler":
        y_arr = np.asarray(y, dtype=np.float64)
        z = np.log1p(np.maximum(y_arr, 0.0)) if self.log_transform else y_arr
        self.mean_ = np.mean(z, axis=0)
        std = np.std(z, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("PPATargetScaler must be fit() before transform().")
        y_arr = np.asarray(y, dtype=np.float64)
        z = np.log1p(np.maximum(y_arr, 0.0)) if self.log_transform else y_arr
        return ((z - self.mean_) / self.std_).astype(np.float32)

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("PPATargetScaler must be fit() before inverse_transform().")
        z = np.asarray(y_scaled, dtype=np.float64) * self.std_ + self.mean_
        if self.log_transform:
            return np.maximum(np.expm1(np.clip(z, -20.0, 20.0)), 0.0).astype(np.float32)
        return z.astype(np.float32)

    def state_dict(self) -> dict[str, list[float] | bool]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler not fitted.")
        return {
            "log_transform": self.log_transform,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "PPATargetScaler":
        obj = cls(log_transform=bool(state["log_transform"]))
        obj.mean_ = np.asarray(state["mean"], dtype=np.float64)
        obj.std_ = np.asarray(state["std"], dtype=np.float64)
        return obj


def group_train_val_test_split(
    samples: Sequence[PPADatasetSample],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[PPADatasetSample], list[PPADatasetSample], list[PPADatasetSample]]:
    """Split samples at the `source_group` level so augmented variants NEVER leak across splits.

    If there are fewer than 3 distinct source groups, falls back cleanly to sample-level
    deterministic splitting so small single-family experiments still work.
    """
    groups: dict[str, list[PPADatasetSample]] = defaultdict(list)
    for s in samples:
        groups[s.source_group].append(s)

    rng = np.random.default_rng(seed)
    group_keys = sorted(groups.keys())

    if len(group_keys) < 3:
        idx = rng.permutation(len(samples))
        n_train = max(int(round(len(samples) * train_frac)), 1)
        n_val = max(int(round(len(samples) * val_frac)), 1) if len(samples) >= 3 else 0
        train_s = [samples[i] for i in idx[:n_train]]
        val_s = [samples[i] for i in idx[n_train : n_train + n_val]]
        test_s = [samples[i] for i in idx[n_train + n_val :]]
        return train_s, val_s, test_s

    rng.shuffle(group_keys)
    n_g = len(group_keys)
    n_train_g = max(int(round(n_g * train_frac)), 1)
    n_val_g = max(int(round(n_g * val_frac)), 1)
    if n_train_g + n_val_g >= n_g:
        n_train_g = max(n_g - 2, 1)
        n_val_g = 1

    train_keys = set(group_keys[:n_train_g])
    val_keys = set(group_keys[n_train_g : n_train_g + n_val_g])

    train_s, val_s, test_s = [], [], []
    for k in group_keys:
        if k in train_keys:
            train_s.extend(groups[k])
        elif k in val_keys:
            val_s.extend(groups[k])
        else:
            test_s.extend(groups[k])

    return train_s, val_s, test_s
