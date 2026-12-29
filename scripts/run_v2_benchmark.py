"""Reproducible v2 benchmark runner for Google Colab:
1. Upgrades cached 1,976 CircuitNet 3.0 SOG graphs with Parker-McCluskey switching-activity &
   glitch-skew features (27 node dims / 56 global dims) + exact post-route endpoint arrival quantiles.
2. Trains LightGBM + XGBoost + 3-Seed Endpoint-Aware Residual BiGNN + Log-Space Stacked Ensemble
   on the exact seed=42 leak-free source-grouped split (train: 1456 / val: 264 / test: 256).
3. Benchmarks Cross-PDK Transfer Learning: fine-tunes the CircuitNet 3.0 foundation GNN onto
   OpenROAD 26Q4 NanGate45 designs vs. training from scratch on the exact 12 unseen test blocks.
"""

from __future__ import annotations

import json
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from open_ppa.data.circuitnet_loader import discover_circuitnet_samples
from open_ppa.data.dataset import TARGET_NAMES, group_train_val_test_split
from open_ppa.dse.explorer import EnsembleSurrogate
from open_ppa.models import TabularPPASurrogate, evaluate_ppa_predictions
from open_ppa.models.gnn_surrogate import GNNPPASurrogate
from open_ppa.sog.features import FEATURE_NAMES, extract_global_features
from open_ppa.sog.graph_builder import NODE_FEATURE_DIM, NODE_TYPE_TO_ID, NODE_TYPES, OP_AREA_WEIGHT


def upgrade_sog_in_place(sog, clock_period_ns: float = 5.0) -> np.ndarray:
    """Upgrade a cached v1 SOGGraph (23->27 node dims, 48->56 global dims) with activity & glitch physics."""
    n = sog.num_nodes
    tids = sog.node_type_ids
    pi_id, po_id, dff_id = NODE_TYPE_TO_ID["PI"], NODE_TYPE_TO_ID["PO"], NODE_TYPE_TO_ID["DFF"]
    not_id, and_id, or_id = NODE_TYPE_TO_ID["NOT_BUF"], NODE_TYPE_TO_ID["AND_NAND"], NODE_TYPE_TO_ID["OR_NOR"]
    xor_id, mux_id, aoi_id = NODE_TYPE_TO_ID["XOR_XNOR"], NODE_TYPE_TO_ID["MUX"], NODE_TYPE_TO_ID["AOI_OAI"]
    is_pi, is_dff = (tids == pi_id), (tids == dff_id)

    adj_bwd: list[list[int]] = [[] for _ in range(n)]
    if sog.num_edges > 0:
        for u, v in zip(sog.edge_index[0].tolist(), sog.edge_index[1].tolist()):
            adj_bwd[v].append(u)

    order = np.argsort(np.where(is_pi | is_dff, -1.0, sog.fwd_depth), kind="mergesort")
    sp = np.full(n, 0.5, dtype=np.float32)
    tr = np.full(n, 0.25, dtype=np.float32)
    gs = np.zeros(n, dtype=np.float32)

    for u in order.tolist():
        if is_pi[u]:
            sp[u], tr[u] = 0.5, 0.5
            continue
        if is_dff[u]:
            sp[u], tr[u] = 0.5, 0.25
            continue
        preds = adj_bwd[u]
        if not preds:
            continue
        in_p = [float(sp[p]) for p in preds]
        in_d = [0.0 if (is_pi[p] or is_dff[p]) else float(sog.fwd_depth[p]) for p in preds]
        if len(in_d) >= 2:
            gs[u] = float(max(in_d) - min(in_d))

        tid = int(tids[u])
        if tid == not_id:
            p1 = 1.0 - in_p[0]
        elif tid == and_id:
            p1 = 1.0
            for pv in in_p:
                p1 *= pv
        elif tid == or_id:
            p0 = 1.0
            for pv in in_p:
                p0 *= (1.0 - pv)
            p1 = 1.0 - p0
        elif tid == xor_id:
            p1 = in_p[0]
            for pv in in_p[1:]:
                p1 = p1 * (1.0 - pv) + (1.0 - p1) * pv
        elif tid == mux_id and len(in_p) >= 2:
            p1 = 0.5 * in_p[0] + 0.5 * in_p[1]
        elif tid == aoi_id:
            p1 = float(np.clip(1.0 - 0.5 * float(np.mean(in_p)), 0.05, 0.95))
        else:
            p1 = float(np.mean(in_p))
        p1 = float(np.clip(p1, 1e-4, 1.0 - 1e-4))
        sp[u] = p1
        tr[u] = float(2.0 * p1 * (1.0 - p1) * (1.0 + 0.08 * min(float(gs[u]), 10.0)))

    sog.signal_prob = sp
    sog.toggle_rate = tr
    sog.glitch_skew = gs
    area_w = np.array([OP_AREA_WEIGHT[NODE_TYPES[int(t)]] for t in tids], dtype=np.float32)
    node_dyn = tr * (1.0 + sog.fanout.astype(np.float32)) * np.maximum(area_w, 0.5)
    base23 = sog.node_features[:, :23]
    sog.node_features = np.column_stack([base23, sp, tr, np.log1p(gs), np.log1p(node_dyn)]).astype(np.float32)
    return extract_global_features(sog, clock_period_ns=clock_period_ns)


def main() -> None:
    drive_root = Path("/content/drive/MyDrive/OpenPPA_Workspace")
    ckpt_dir = drive_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"OpenPPA v2 Benchmark | GPU={gpu_name} | node_dim={NODE_FEATURE_DIM} | global_dim={len(FEATURE_NAMES)}", flush=True)

    # 1. Load cached 1,976 CircuitNet 3.0 SOG graphs
    cn_cache = drive_root / "sog_cache" / "dataset_circuitnet3_full_unique.pkl"
    with cn_cache.open("rb") as f:
        cn_samples = pickle.load(f)
    print(f"Loaded {len(cn_samples)} cached CircuitNet 3.0 SOG graphs.", flush=True)

    # Ensure CircuitNet 3.0 raw files exist on fast local SSD for exact post-route endpoint quantiles
    cn_root = Path("/content/circuitnet3_raw")
    cn_root.mkdir(exist_ok=True)
    if not any(cn_root.rglob("feature.json")):
        print("Downloading & extracting SKLP-EDA-LAB/CircuitNet3.0 to local SSD...", flush=True)
        zip_path = hf_hub_download(repo_id="SKLP-EDA-LAB/CircuitNet3.0", filename="circuitNetv3.zip", repo_type="dataset")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cn_root)

    t0 = time.perf_counter()
    cn_meta = discover_circuitnet_samples(cn_root, max_samples=None, include_augmented=True, deduplicate_rtl=True)
    ep_q_map = {
        m.design_id: np.asarray(m.endpoint_at_quantiles, dtype=np.float32)
        for m in cn_meta
        if m.endpoint_at_quantiles is not None
    }
    for s in cn_samples:
        s.global_features = upgrade_sog_in_place(s.sog, clock_period_ns=s.clock_period_ns)
        s.endpoint_at_quantiles = ep_q_map.get(s.design_id, None)
    ep_attached = sum(1 for s in cn_samples if s.endpoint_at_quantiles is not None)
    print(
        f"Upgraded {len(cn_samples)} SOG graphs to 27/56 dims & attached {ep_attached} endpoint quantile profiles in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Save v2 upgraded cache cleanly
    v2_cache = drive_root / "sog_cache" / "dataset_circuitnet3_v2_27_56d.pkl"
    with v2_cache.open("wb") as f:
        pickle.dump(cn_samples, f)

    # Exact same leak-free split (seed=42 -> 1456 / 264 / 256)
    tr_c, va_c, te_c = group_train_val_test_split(cn_samples, train_frac=0.75, val_frac=0.125, seed=42)
    print(f"CircuitNet 3.0 v2 split -> train: {len(tr_c)}, val: {len(va_c)}, test: {len(te_c)}", flush=True)

    # 2. Tabular ensembles on 56 physics-activity features
    t_tab = time.perf_counter()
    m_lgb_v2 = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(tr_c)
    m_lgb_v2.save(ckpt_dir / "lgb_circuitnet3_v2.pkl")
    m_xgb_v2 = TabularPPASurrogate(backend="xgboost", n_ensemble=5, seed=42).fit(tr_c)
    m_xgb_v2.save(ckpt_dir / "xgb_circuitnet3_v2.pkl")
    print(f"Trained LightGBM + XGBoost v2 (56d) in {time.perf_counter()-t_tab:.1f}s", flush=True)

    # 3. 3-Seed Endpoint-Aware Residual BiGNN (RTL-Timer SmoothMax endpoint supervision!)
    gnn_models = []
    gnn_val_losses = []
    for seed in (42, 137, 2026):
        t_s = time.perf_counter()
        ckpt = ckpt_dir / f"ep_res_gnn_v2_s{seed}.pt"
        m = GNNPPASurrogate(hidden_dim=192, num_layers=6, dropout=0.12, seed=seed)
        h = m.fit(
            tr_c,
            val_samples=va_c,
            epochs=110,
            batch_size=16,
            lr=8e-4,
            weight_decay=2e-4,
            patience=22,
            aux_ep_weight=0.35,
            checkpoint_path=ckpt,
            use_amp=True,
            verbose=False,
        )
        print(f"  Endpoint BiGNN seed={seed}: best_val={h.best_val_loss:.4f} @ ep {h.best_epoch} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        gnn_models.append(m)
        gnn_val_losses.append(round(h.best_val_loss, 4))

    m_gnn_3seed = EnsembleSurrogate(gnn_models)
    m_stack_v2 = EnsembleSurrogate([m_lgb_v2, m_xgb_v2, m_gnn_3seed]).fit_weights(va_c)

    y_te = np.stack([s.targets for s in te_c], axis=0)
    p_lgb, _ = m_lgb_v2.predict(te_c)
    p_xgb, _ = m_xgb_v2.predict(te_c)
    p_g1, _ = gnn_models[0].predict(te_c, mc_samples=10)
    p_g3, _ = m_gnn_3seed.predict(te_c)
    p_stk, _ = m_stack_v2.predict(te_c)

    # 4. Cross-PDK Transfer Learning: CircuitNet 3.0 Foundation -> OpenROAD 26Q4 NanGate45
    or_cache = drive_root / "sog_cache" / "dataset_synthetic_sweep_nangate45.pkl"
    with or_cache.open("rb") as f:
        or_samples = pickle.load(f)
    for s in or_samples:
        s.global_features = upgrade_sog_in_place(s.sog, clock_period_ns=s.clock_period_ns)
        s.endpoint_at_quantiles = None

    or_tr, or_va, or_te = group_train_val_test_split(or_samples, train_frac=0.70, val_frac=0.15, seed=42)
    y_or_te = np.stack([s.targets for s in or_te], axis=0)

    or_gnn_scratch = GNNPPASurrogate(hidden_dim=192, num_layers=6, dropout=0.12, seed=42)
    or_gnn_scratch.fit(or_tr, val_samples=or_va, epochs=90, batch_size=8, lr=8e-4, patience=20, verbose=False)
    p_or_scratch, _ = or_gnn_scratch.predict(or_te, mc_samples=10)

    or_gnn_ft = GNNPPASurrogate.load(ckpt_dir / "ep_res_gnn_v2_s42.pt")
    or_gnn_ft.fine_tune(
        or_tr,
        target_val_samples=or_va,
        epochs=80,
        batch_size=8,
        lr=4e-4,
        backbone_lr_mult=0.25,
        patience=20,
        checkpoint_path=ckpt_dir / "ft_openroad_ng45_gnn.pt",
        verbose=False,
    )
    p_or_ft, _ = or_gnn_ft.predict(or_te, mc_samples=10)

    or_lgb = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(or_tr)
    or_stack_ft = EnsembleSurrogate([or_lgb, or_gnn_ft]).fit_weights(or_va)
    p_or_stack_ft, _ = or_stack_ft.predict(or_te)

    v2_summary = {
        "hardware": gpu_name,
        "circuitnet3_v2": {
            "n_samples": len(cn_samples),
            "ep_quantiles_attached": ep_attached,
            "split": {"train": len(tr_c), "val": len(va_c), "test": len(te_c)},
            "gnn_3seed_val_losses": gnn_val_losses,
            "stack_weights_LGB_XGB_3SeedGNN": np.round(m_stack_v2.weights, 4).tolist(),
            "metrics": {
                "LightGBM_v2_56d": evaluate_ppa_predictions(y_te, p_lgb, target_names=TARGET_NAMES, top_k=20),
                "XGBoost_v2_56d": evaluate_ppa_predictions(y_te, p_xgb, target_names=TARGET_NAMES, top_k=20),
                "Endpoint_BiGNN_Single": evaluate_ppa_predictions(y_te, p_g1, target_names=TARGET_NAMES, top_k=20),
                "Endpoint_BiGNN_3Seed": evaluate_ppa_predictions(y_te, p_g3, target_names=TARGET_NAMES, top_k=20),
                "Stacked_Ensemble_v2": evaluate_ppa_predictions(y_te, p_stk, target_names=TARGET_NAMES, top_k=20),
            },
        },
        "openroad_ng45_transfer": {
            "split": {"train": len(or_tr), "val": len(or_va), "test": len(or_te)},
            "FromScratch_BiGNN": evaluate_ppa_predictions(y_or_te, p_or_scratch, target_names=TARGET_NAMES, top_k=5),
            "FineTuned_CircuitNet_to_OpenROAD_BiGNN": evaluate_ppa_predictions(y_or_te, p_or_ft, target_names=TARGET_NAMES, top_k=5),
            "FineTuned_Stacked_OpenROAD": evaluate_ppa_predictions(y_or_te, p_or_stack_ft, target_names=TARGET_NAMES, top_k=5),
        },
    }
    out_file = ckpt_dir / "v2_upgrade_and_transfer_results.json"
    out_file.write_text(json.dumps(v2_summary, indent=2), encoding="utf-8")
    print("V2_RESULTS_JSON:\n" + json.dumps(v2_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
