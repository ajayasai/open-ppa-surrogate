"""MasterRTL-style bagged Gradient Boosted Tree surrogate with uncertainty estimation.

Automatically selects the strongest available backend:
  1. LightGBM (recommended for fast CPU/Colab tabular baselines)
  2. XGBoost
  3. scikit-learn HistGradientBoostingRegressor
  4. Pure-NumPy regularized Ridge fallback (zero-dependency smoke testing)
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from open_ppa.data.dataset import PPADatasetSample, PPATargetScaler


class _NumpyRidgeRegressor:
    """Zero-dependency standardized L2 linear regressor fallback for local tests."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyRidgeRegressor":
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        self.x_mean_ = np.mean(X64, axis=0)
        std = np.std(X64, axis=0)
        self.x_std_ = np.where(std < 1e-8, 1.0, std)
        Xn = (X64 - self.x_mean_) / self.x_std_
        self.b_ = float(np.mean(y64))
        yc = y64 - self.b_
        d = Xn.shape[1]
        A = Xn.T @ Xn + self.alpha * np.eye(d, dtype=np.float64)
        self.w_ = np.linalg.solve(A, Xn.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.x_mean_ is not None and self.x_std_ is not None and self.w_ is not None
        Xn = (np.asarray(X, dtype=np.float64) - self.x_mean_) / self.x_std_
        return (Xn @ self.w_ + self.b_).astype(np.float32)


def _detect_backend(preferred: str) -> str:
    if preferred != "auto":
        return preferred
    for name, mod in (
        ("lightgbm", "lightgbm"),
        ("xgboost", "xgboost"),
        ("sklearn", "sklearn.ensemble"),
    ):
        try:
            __import__(mod)
            return name
        except ImportError:
            continue
    return "numpy_ridge"


def _make_single_regressor(backend: str, seed: int) -> Any:
    if backend == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=5,
            random_state=seed,
            verbosity=-1,
        )
    if backend == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
    if backend == "sklearn":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=seed,
        )
    return _NumpyRidgeRegressor(alpha=1.5)


class TabularPPASurrogate:
    """Bagged multi-target PPA predictor trained on 48-dim MasterRTL SOG features."""

    def __init__(
        self,
        backend: Literal["auto", "lightgbm", "xgboost", "sklearn", "numpy_ridge"] = "auto",
        n_ensemble: int = 5,
        log_targets: bool = True,
        seed: int = 42,
    ) -> None:
        self.backend = _detect_backend(backend)
        self.n_ensemble = max(int(n_ensemble), 1)
        self.seed = seed
        self.scaler = PPATargetScaler(log_transform=log_targets)
        # models_[target_idx][member_idx]
        self.models_: list[list[Any]] = []
        self.num_targets_: int = 0

    def fit_arrays(self, X: np.ndarray, y: np.ndarray) -> "TabularPPASurrogate":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]

        y_scaled = self.scaler.fit(y_arr).transform(y_arr)
        n_samples, self.num_targets_ = y_scaled.shape
        rng = np.random.default_rng(self.seed)

        self.models_ = []
        for t in range(self.num_targets_):
            members: list[Any] = []
            for m in range(self.n_ensemble):
                # Member 0 sees full training set; remaining members use bootstrap resamples
                # to estimate epistemic uncertainty for active-learning DSE.
                if m == 0 or n_samples < 8:
                    idx = np.arange(n_samples)
                else:
                    idx = rng.integers(0, n_samples, size=n_samples)
                reg = _make_single_regressor(self.backend, seed=self.seed + 100 * t + m)
                reg.fit(X_arr[idx], y_scaled[idx, t])
                members.append(reg)
            self.models_.append(members)
        return self

    def fit(self, samples: Sequence[PPADatasetSample]) -> "TabularPPASurrogate":
        X = np.stack([s.global_features for s in samples], axis=0)
        y = np.stack([s.targets for s in samples], axis=0)
        return self.fit_arrays(X, y)

    def predict_arrays(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean_pred, std_pred)` in original physical units (`um^2`, `ns`, `mW`)."""
        if not self.models_:
            raise RuntimeError("TabularPPASurrogate must be fit() before predict().")
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]

        member_preds = np.zeros((self.n_ensemble, n, self.num_targets_), dtype=np.float32)
        for m in range(self.n_ensemble):
            scaled_cols = np.column_stack(
                [self.models_[t][m].predict(X_arr) for t in range(self.num_targets_)]
            )
            member_preds[m] = self.scaler.inverse_transform(scaled_cols)

        mean_pred = np.mean(member_preds, axis=0)
        std_pred = np.std(member_preds, axis=0)
        return mean_pred.astype(np.float32), std_pred.astype(np.float32)

    def predict(self, samples: Sequence[PPADatasetSample]) -> tuple[np.ndarray, np.ndarray]:
        X = np.stack([s.global_features for s in samples], axis=0)
        return self.predict_arrays(X)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "TabularPPASurrogate":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected TabularPPASurrogate, got {type(obj)}")
        return obj
