"""Pure-PyTorch Endpoint-Aware Residual Bidirectional Circuit GNN for RTL-stage PPA Prediction.

Hardware-specific inductive biases:
1. Bidirectional Edge Message Passing (inspired by TimingGNN / RTL-Timer):
   - Forward messages (src -> dst) model Arrival Time & switching activity propagation.
   - Backward messages (dst -> src) model Required Time & capacitive load backpropagation.
2. RTL-Timer-Style Per-Endpoint Timing Head + Multi-Temperature SmoothMax:
   - Predicts arrival times at every register/PO endpoint (`is_endpoint`), aggregates them
     via differentiable SmoothMax (`LogSumExp`) across 4 temperatures (`p50..max`), anchors
     the graph-level timing head, and supports dense 4-quantile auxiliary endpoint supervision.
3. Residual Global-Skip with OOD Clipping:
   - Direct linear skip from clipped standardized global SOG features captures extensive
     Area/Power scaling immediately while the 6-layer GNN models non-linear physical residuals.
4. Pure PyTorch (`index_add_` / `scatter_reduce_`) + MC-Dropout + Transfer Fine-Tuning:
   - Full CUDA AMP speed on Colab GPUs with ZERO `torch-scatter`/`torch-geometric` wheel errors.
   - Built-in `fine_tune()` adapts a CircuitNet 3.0 foundation checkpoint to any new PDK.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from open_ppa.data.dataset import PPADatasetSample, PPATargetScaler
from open_ppa.sog.features import FEATURE_NAMES
from open_ppa.sog.graph_builder import NODE_FEATURE_DIM, NODE_TYPES

# Column index of `is_endpoint` inside `SOGGraph.node_features`:
# 11 one-hot node types + 11 preceding continuous features -> index 22
ENDPOINT_FEAT_COL: int = len(NODE_TYPES) + 11

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - handled cleanly on CPU-only dev boxes
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for BidirectionalCircuitGNN. "
            "On Google Colab it is preinstalled; locally run `pip install torch`."
        )


def _scatter_mean(src: "torch.Tensor", index: "torch.Tensor", dim_size: int) -> "torch.Tensor":
    """Pure-PyTorch mean aggregation onto destination nodes."""
    out = torch.zeros((dim_size, src.size(-1)), device=src.device, dtype=src.dtype)
    if index.numel() == 0:
        return out
    out.index_add_(0, index, src)
    deg = torch.zeros((dim_size, 1), device=src.device, dtype=src.dtype)
    ones = torch.ones((index.numel(), 1), device=src.device, dtype=src.dtype)
    deg.index_add_(0, index, ones)
    return out / deg.clamp(min=1.0)


def _scatter_sum(src: "torch.Tensor", index: "torch.Tensor", dim_size: int) -> "torch.Tensor":
    out = torch.zeros((dim_size, src.size(-1)), device=src.device, dtype=src.dtype)
    if index.numel() == 0:
        return out
    out.index_add_(0, index, src)
    return out


def _scatter_max(src: "torch.Tensor", index: "torch.Tensor", dim_size: int) -> "torch.Tensor":
    """Pure-PyTorch max pooling onto graph/node indices (uses PyTorch >=2.0 scatter_reduce)."""
    if index.numel() == 0:
        return torch.zeros((dim_size, src.size(-1)), device=src.device, dtype=src.dtype)
    out = torch.full((dim_size, src.size(-1)), float("-inf"), device=src.device, dtype=src.dtype)
    idx_exp = index.unsqueeze(-1).expand(-1, src.size(-1))
    out.scatter_reduce_(0, idx_exp, src, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _masked_smoothmax_quantiles(
    node_scores: "torch.Tensor",
    mask: "torch.Tensor",
    batch: "torch.Tensor",
    num_graphs: int,
    betas: tuple[float, ...] = (0.0, 1.5, 5.0, 12.0),
) -> "torch.Tensor":
    """Differentiable multi-temperature SmoothMax pooling over endpoint nodes -> shape [B, 4].

    `beta = 0.0` computes the masked mean (~p50 proxy), while larger `beta` values smoothly
    approach p75, p90, and max arrival time across all register/PO endpoints in each graph.
    """
    # Ensure every graph has at least one active node (fallback to all nodes if mask empty for a graph)
    mask_f = mask.to(dtype=node_scores.dtype).unsqueeze(-1)  # [N, 1]
    ep_count = _scatter_sum(mask_f, batch, num_graphs)       # [B, 1]
    has_ep = (ep_count[batch] > 0.5)
    eff_mask = torch.where(has_ep, mask_f, torch.ones_like(mask_f))  # [N, 1]
    eff_count = _scatter_sum(eff_mask, batch, num_graphs).clamp(min=1.0)

    # Shift masked-out entries to -1e4 for max/softmax stability
    s = node_scores.unsqueeze(-1)  # [N, 1]
    s_masked = torch.where(eff_mask > 0.5, s, torch.full_like(s, -1e4))
    max_s = _scatter_max(s_masked, batch, num_graphs)  # [B, 1]

    outs = []
    for beta in betas:
        if beta <= 0.0:
            mean_v = _scatter_sum(s * eff_mask, batch, num_graphs) / eff_count
            outs.append(mean_v)
        else:
            # Softmax-weighted expectation (Boltzmann operator): strictly bounded in [min, max]!
            logits = (beta * (s - max_s[batch])).clamp(min=-30.0, max=0.0)
            w = torch.exp(logits) * eff_mask
            w_sum = _scatter_sum(w, batch, num_graphs).clamp(min=1e-8)
            outs.append(_scatter_sum(s * w, batch, num_graphs) / w_sum)
    return torch.cat(outs, dim=-1)  # [B, 4]


if TORCH_AVAILABLE:

    class BidirectionalCircuitLayer(nn.Module):
        """One forward/backward circuit message-passing block with a Virtual Global Node."""

        def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.fwd_msg = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.bwd_msg = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.node_update = nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.vn_update = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.vn_norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            h: torch.Tensor,
            edge_index: torch.Tensor,
            batch: torch.Tensor,
            vn: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            num_nodes = h.size(0)
            num_graphs = vn.size(0)

            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                m_fwd = self.fwd_msg(torch.cat([h[src], h[dst]], dim=-1))
                agg_fwd = _scatter_mean(m_fwd, dst, num_nodes)
                m_bwd = self.bwd_msg(torch.cat([h[dst], h[src]], dim=-1))
                agg_bwd = _scatter_mean(m_bwd, src, num_nodes)
            else:
                agg_fwd = torch.zeros_like(h)
                agg_bwd = torch.zeros_like(h)

            vn_broadcast = vn[batch]
            h_next = self.node_update(torch.cat([h, agg_fwd, agg_bwd, vn_broadcast], dim=-1))
            h = self.norm(h + self.dropout(h_next))

            pooled_mean = _scatter_mean(h, batch, num_graphs)
            vn_next = self.vn_update(torch.cat([vn, pooled_mean], dim=-1))
            vn = self.vn_norm(vn + self.dropout(vn_next))
            return h, vn


    class BidirectionalCircuitGNN(nn.Module):
        """Endpoint-Aware Residual Bidirectional GNN predicting [Area, Arrival Time, Power]
        plus auxiliary per-endpoint timing quantiles `[p50, p75, p90, max]`.
        """

        def __init__(
            self,
            node_in_dim: int = NODE_FEATURE_DIM,
            global_in_dim: int = len(FEATURE_NAMES),
            hidden_dim: int = 192,
            num_layers: int = 6,
            num_targets: int = 3,
            dropout: float = 0.12,
        ) -> None:
            super().__init__()
            self.node_in_dim = node_in_dim
            self.global_in_dim = global_in_dim
            self.hidden_dim = hidden_dim
            self.num_targets = num_targets

            self.node_encoder = nn.Sequential(
                nn.Linear(node_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.global_encoder = nn.Sequential(
                nn.Linear(global_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.layers = nn.ModuleList(
                [BidirectionalCircuitLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)]
            )
            self.attn_gate = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            # RTL-Timer-inspired per-endpoint arrival-time predictor
            self.endpoint_at_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
            # Maps 4 SmoothMax endpoint timing summaries -> timing head skip & calibration
            self.ep_timing_proj = nn.Linear(4, 1)

            # Readout combines: mean + max + log1p(|sum|) + attn + virtual_node + global_enc = 6*H + 4
            readout_dim = hidden_dim * 6 + 4
            self.shared_trunk = nn.Sequential(
                nn.Linear(readout_dim, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, 1),
                    )
                    for _ in range(num_targets)
                ]
            )
            self.global_skip = nn.Linear(global_in_dim, num_targets)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            batch: torch.Tensor,
            global_feats: torch.Tensor,
            return_endpoint_quantiles: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            num_graphs = global_feats.size(0)
            h = self.node_encoder(x)
            g_enc = self.global_encoder(global_feats)
            vn = g_enc

            for layer in self.layers:
                h, vn = layer(h, edge_index, batch, vn)

            # Per-endpoint arrival-time prediction & multi-temperature SmoothMax pooling
            node_at = self.endpoint_at_head(h).squeeze(-1)  # [N]
            if x.size(-1) > ENDPOINT_FEAT_COL:
                ep_mask = x[:, ENDPOINT_FEAT_COL] > 0.5
            else:
                ep_mask = torch.ones_like(node_at, dtype=torch.bool)
            ep_quantiles = _masked_smoothmax_quantiles(node_at, ep_mask, batch, num_graphs)  # [B, 4]

            # Extensive (log1p-sum) + Intensive (mean, max, learned attention) pooling
            pool_mean = _scatter_mean(h, batch, num_graphs)
            pool_max = _scatter_max(h, batch, num_graphs)
            raw_sum = _scatter_sum(h, batch, num_graphs)
            pool_logsum = torch.sign(raw_sum) * torch.log1p(torch.abs(raw_sum))

            logits = self.attn_gate(h).squeeze(-1)
            max_logits = _scatter_max(logits.unsqueeze(-1), batch, num_graphs).squeeze(-1)
            exp_w = torch.exp((logits - max_logits[batch]).clamp(min=-20.0, max=20.0))
            sum_exp = _scatter_sum(exp_w.unsqueeze(-1), batch, num_graphs).squeeze(-1).clamp(min=1e-8)
            attn_w = (exp_w / sum_exp[batch]).unsqueeze(-1)
            pool_attn = _scatter_sum(h * attn_w, batch, num_graphs)

            graph_repr = torch.cat(
                [pool_mean, pool_max, pool_logsum, pool_attn, vn, g_enc, ep_quantiles],
                dim=-1,
            )
            trunk = self.shared_trunk(graph_repr)
            gnn_delta = torch.cat([head(trunk) for head in self.heads], dim=-1)
            preds = gnn_delta + self.global_skip(global_feats)

            # Anchor Arrival Time prediction (column 1) with endpoint SmoothMax skip
            if self.num_targets >= 2:
                ep_anchor = self.ep_timing_proj(ep_quantiles)
                preds = torch.cat(
                    [preds[:, :1], preds[:, 1:2] + ep_anchor, preds[:, 2:]],
                    dim=-1,
                )

            if return_endpoint_quantiles:
                return preds, ep_quantiles
            return preds


@dataclass
class GNNTrainingHistory:
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    best_val_loss: float


def collate_sog_batch(
    samples: Sequence[PPADatasetSample],
    global_mean: np.ndarray,
    global_std: np.ndarray,
    target_scaler: Optional[PPATargetScaler] = None,
    device: str = "cpu",
) -> dict[str, "torch.Tensor"]:
    """Pack a list of variable-size SOGGraphs into one disjoint batched CUDA/CPU graph."""
    _require_torch()
    xs, edges, batches, g_feats, ys = [], [], [], [], []
    ep_qs, ep_has = [], []
    offset = 0
    node_dim = samples[0].sog.node_features.shape[1] if (samples and samples[0].sog.num_nodes > 0) else NODE_FEATURE_DIM

    for g_idx, s in enumerate(samples):
        n = s.sog.num_nodes
        if n == 0:
            xs.append(np.zeros((1, node_dim), dtype=np.float32))
            batches.append(np.full(1, g_idx, dtype=np.int64))
            offset += 1
        else:
            xs.append(s.sog.node_features)
            if s.sog.num_edges > 0:
                edges.append(s.sog.edge_index + offset)
            batches.append(np.full(n, g_idx, dtype=np.int64))
            offset += n

        # Clamp standardized global features to prevent OOD linear-skip expm1 blowups
        gf_norm = np.clip((s.global_features.astype(np.float64) - global_mean) / global_std, -6.0, 6.0)
        g_feats.append(gf_norm.astype(np.float32))
        ys.append(s.targets.astype(np.float32))

        if s.endpoint_at_quantiles is not None and len(s.endpoint_at_quantiles) == 4:
            ep_qs.append(np.asarray(s.endpoint_at_quantiles, dtype=np.float32))
            ep_has.append(1.0)
        else:
            ep_qs.append(np.zeros(4, dtype=np.float32))
            ep_has.append(0.0)

    x_t = torch.from_numpy(np.concatenate(xs, axis=0)).to(device)
    if edges:
        edge_t = torch.from_numpy(np.concatenate(edges, axis=1)).to(device)
    else:
        edge_t = torch.zeros((2, 0), dtype=torch.long, device=device)
    batch_t = torch.from_numpy(np.concatenate(batches, axis=0)).to(device)
    g_t = torch.from_numpy(np.stack(g_feats, axis=0)).to(device)

    y_np = np.stack(ys, axis=0)
    ep_np = np.stack(ep_qs, axis=0)
    if target_scaler is not None:
        y_np = target_scaler.transform(y_np)
        # Scale endpoint arrival quantiles into the SAME standardized log1p space as Target 1 (AT)
        if target_scaler.mean_ is not None and target_scaler.std_ is not None and target_scaler.mean_.size >= 2:
            z_ep = np.log1p(np.maximum(ep_np.astype(np.float64), 0.0)) if target_scaler.log_transform else ep_np.astype(np.float64)
            ep_np = ((z_ep - target_scaler.mean_[1]) / target_scaler.std_[1]).astype(np.float32)

    return {
        "x": x_t,
        "edge_index": edge_t,
        "batch": batch_t,
        "global_feats": g_t,
        "y": torch.from_numpy(y_np).to(device),
        "ep_q": torch.from_numpy(ep_np).to(device),
        "ep_has": torch.tensor(ep_has, dtype=torch.float32, device=device),
    }


class GNNPPASurrogate:
    """High-level trainer, transfer fine-tuner, checkpointer, and MC-Dropout inference wrapper."""

    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 6,
        num_targets: int = 3,
        dropout: float = 0.12,
        node_in_dim: int = NODE_FEATURE_DIM,
        global_in_dim: int = len(FEATURE_NAMES),
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        _require_torch()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_targets = num_targets
        self.dropout = dropout
        self.node_in_dim = node_in_dim
        self.global_in_dim = global_in_dim
        self.model = BidirectionalCircuitGNN(
            node_in_dim=node_in_dim,
            global_in_dim=global_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_targets=num_targets,
            dropout=dropout,
        ).to(self.device)
        self.target_scaler = PPATargetScaler(log_transform=True)
        self.global_mean_: np.ndarray = np.zeros(global_in_dim, dtype=np.float64)
        self.global_std_: np.ndarray = np.ones(global_in_dim, dtype=np.float64)

    def _compute_loss(
        self,
        preds: "torch.Tensor",
        ep_pred: "torch.Tensor",
        batch: dict[str, "torch.Tensor"],
        aux_ep_weight: float = 0.35,
    ) -> "torch.Tensor":
        main_loss = F.smooth_l1_loss(preds, batch["y"])
        if aux_ep_weight > 0.0 and torch.any(batch["ep_has"] > 0.5):
            mask = (batch["ep_has"] > 0.5).unsqueeze(-1)  # [B, 1]
            ep_elem = F.smooth_l1_loss(ep_pred, batch["ep_q"], reduction="none")
            aux_loss = (ep_elem * mask).sum() / (mask.sum() * ep_pred.size(-1)).clamp(min=1.0)
            return main_loss + aux_ep_weight * aux_loss
        return main_loss

    def fit(
        self,
        train_samples: Sequence[PPADatasetSample],
        val_samples: Optional[Sequence[PPADatasetSample]] = None,
        epochs: int = 120,
        batch_size: int = 16,
        lr: float = 8e-4,
        weight_decay: float = 2e-4,
        patience: int = 25,
        aux_ep_weight: float = 0.35,
        checkpoint_path: Optional[str | Path] = None,
        use_amp: bool = True,
        verbose: bool = True,
        backbone_lr_mult: float = 1.0,
    ) -> GNNTrainingHistory:
        """Train BidirectionalCircuitGNN with Huber + Endpoint Quantile loss and cosine LR."""
        if not train_samples:
            raise ValueError("train_samples cannot be empty.")

        # Fit scalers strictly on training split
        all_g = np.stack([s.global_features for s in train_samples], axis=0).astype(np.float64)
        self.global_mean_ = np.mean(all_g, axis=0)
        std = np.std(all_g, axis=0)
        self.global_std_ = np.where(std < 1e-8, 1.0, std)

        all_y = np.stack([s.targets for s in train_samples], axis=0)
        self.target_scaler.fit(all_y)

        if backbone_lr_mult < 1.0:
            head_names = ("heads", "global_skip", "ep_timing_proj", "endpoint_at_head")
            head_params, bb_params = [], []
            for n, p in self.model.named_parameters():
                if any(n.startswith(hn) for hn in head_names):
                    head_params.append(p)
                else:
                    bb_params.append(p)
            optimizer = torch.optim.AdamW(
                [
                    {"params": bb_params, "lr": lr * backbone_lr_mult},
                    {"params": head_params, "lr": lr},
                ],
                weight_decay=weight_decay,
            )
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        amp_enabled = use_amp and self.device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

        rng = np.random.default_rng(42)
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_val = float("inf")
        best_epoch = 0
        best_state: Optional[dict[str, Any]] = None
        stale = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            order = rng.permutation(len(train_samples))
            ep_loss = 0.0
            n_batches = 0

            for start in range(0, len(order), batch_size):
                batch_items = [train_samples[i] for i in order[start : start + batch_size]]
                batch = collate_sog_batch(
                    batch_items,
                    self.global_mean_,
                    self.global_std_,
                    self.target_scaler,
                    device=self.device,
                )
                optimizer.zero_grad(set_to_none=True)
                if amp_enabled and scaler is not None:
                    with torch.amp.autocast("cuda"):
                        pred, ep_pred = self.model(
                            batch["x"], batch["edge_index"], batch["batch"], batch["global_feats"],
                            return_endpoint_quantiles=True,
                        )
                        loss = self._compute_loss(pred, ep_pred, batch, aux_ep_weight=aux_ep_weight)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    pred, ep_pred = self.model(
                        batch["x"], batch["edge_index"], batch["batch"], batch["global_feats"],
                        return_endpoint_quantiles=True,
                    )
                    loss = self._compute_loss(pred, ep_pred, batch, aux_ep_weight=aux_ep_weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                    optimizer.step()

                ep_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_train = ep_loss / max(n_batches, 1)
            train_losses.append(avg_train)

            eval_set = val_samples if val_samples else train_samples
            val_loss = self._eval_loss(eval_set, batch_size=batch_size)
            val_losses.append(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                stale = 0
                if checkpoint_path is not None:
                    self.save(checkpoint_path)
            else:
                stale += 1

            if verbose and (epoch == 1 or epoch % 15 == 0 or epoch == epochs):
                print(f"[Epoch {epoch:03d}/{epochs:03d}] train_loss={avg_train:.4f} val_loss={val_loss:.4f} best={best_val:.4f}")

            if stale >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        return GNNTrainingHistory(
            train_losses=train_losses,
            val_losses=val_losses,
            best_epoch=best_epoch,
            best_val_loss=best_val,
        )

    def fine_tune(
        self,
        target_train_samples: Sequence[PPADatasetSample],
        target_val_samples: Optional[Sequence[PPADatasetSample]] = None,
        epochs: int = 60,
        batch_size: int = 8,
        lr: float = 4e-4,
        backbone_lr_mult: float = 0.25,
        patience: int = 18,
        checkpoint_path: Optional[str | Path] = None,
        verbose: bool = True,
    ) -> GNNTrainingHistory:
        """Transfer-learn a pre-trained foundation GNN (e.g., CircuitNet 3.0) onto a new target PDK.

        Preserves the pre-trained bidirectional circuit message-passing backbone with a gentle
        learning rate (`backbone_lr_mult * lr`) while adapting output heads and target scalers.
        """
        return self.fit(
            train_samples=target_train_samples,
            val_samples=target_val_samples,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=3e-4,
            patience=patience,
            aux_ep_weight=0.25,
            checkpoint_path=checkpoint_path,
            verbose=verbose,
            backbone_lr_mult=backbone_lr_mult,
        )

    def _eval_loss(self, samples: Sequence[PPADatasetSample], batch_size: int = 32) -> float:
        self.model.eval()
        total = 0.0
        n_batches = 0
        with torch.no_grad():
            for start in range(0, len(samples), batch_size):
                batch = collate_sog_batch(
                    samples[start : start + batch_size],
                    self.global_mean_,
                    self.global_std_,
                    self.target_scaler,
                    device=self.device,
                )
                pred = self.model(batch["x"], batch["edge_index"], batch["batch"], batch["global_feats"])
                total += float(F.smooth_l1_loss(pred, batch["y"]).item())
                n_batches += 1
        return total / max(n_batches, 1)

    def predict(
        self,
        samples: Sequence[PPADatasetSample],
        batch_size: int = 32,
        mc_samples: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict `(mean, std)` in physical units using MC-Dropout for epistemic uncertainty."""
        if not samples:
            empty = np.zeros((0, self.num_targets), dtype=np.float32)
            return empty, empty

        runs = max(int(mc_samples), 1)
        all_runs = np.zeros((runs, len(samples), self.num_targets), dtype=np.float32)

        for r in range(runs):
            self.model.train(runs > 1)
            preds_list = []
            with torch.no_grad():
                for start in range(0, len(samples), batch_size):
                    batch = collate_sog_batch(
                        samples[start : start + batch_size],
                        self.global_mean_,
                        self.global_std_,
                        target_scaler=None,
                        device=self.device,
                    )
                    out_scaled = self.model(
                        batch["x"], batch["edge_index"], batch["batch"], batch["global_feats"]
                    ).cpu().numpy()
                    preds_list.append(self.target_scaler.inverse_transform(out_scaled))
            all_runs[r] = np.concatenate(preds_list, axis=0)

        self.model.eval()
        return np.mean(all_runs, axis=0).astype(np.float32), np.std(all_runs, axis=0).astype(np.float32)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "num_targets": self.num_targets,
                "dropout": self.dropout,
                "node_in_dim": self.node_in_dim,
                "global_in_dim": self.global_in_dim,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "target_scaler": self.target_scaler.state_dict(),
            "global_mean": self.global_mean_.tolist(),
            "global_std": self.global_std_.tolist(),
        }
        torch.save(payload, out)

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "GNNPPASurrogate":
        _require_torch()
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = payload["config"]
        obj = cls(
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            num_targets=cfg["num_targets"],
            dropout=cfg["dropout"],
            node_in_dim=cfg.get("node_in_dim", NODE_FEATURE_DIM),
            global_in_dim=cfg.get("global_in_dim", len(FEATURE_NAMES)),
            device=device,
        )
        obj.model.load_state_dict({k: v.to(obj.device) for k, v in payload["state_dict"].items()})
        obj.target_scaler = PPATargetScaler.from_state_dict(payload["target_scaler"])
        obj.global_mean_ = np.asarray(payload["global_mean"], dtype=np.float64)
        obj.global_std_ = np.asarray(payload["global_std"], dtype=np.float64)
        return obj
