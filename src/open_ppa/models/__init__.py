"""Hardware-aware PPA surrogate models (GBDT baseline + Direction-Aware GNN) and metrics."""

from .metrics import evaluate_ppa_predictions, mape, r2_score, spearman_rank_corr, top_k_recall
from .tabular_surrogate import TabularPPASurrogate

__all__ = [
    "evaluate_ppa_predictions",
    "r2_score",
    "mape",
    "spearman_rank_corr",
    "top_k_recall",
    "TabularPPASurrogate",
]
