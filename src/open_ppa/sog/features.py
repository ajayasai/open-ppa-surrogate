"""MasterRTL / RTL-Timer-inspired structural feature extraction from SOG graphs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .graph_builder import NODE_TYPE_TO_ID, NODE_TYPES, OP_AREA_WEIGHT, OP_DELAY_WEIGHT, SOGGraph

FEATURE_NAMES: tuple[str, ...] = (
    # Scale & composition (log1p + raw ratios)
    "log_num_nodes",
    "log_num_edges",
    "log_num_comb",
    "log_num_dff",
    "log_num_pi",
    "log_num_po",
    "edge_to_node_ratio",
    "dff_ratio",
    "comb_per_dff",
    "io_ratio",
    # Area & power structural proxies
    "log_area_proxy_ge",
    "log_comb_area_proxy",
    "log_seq_area_proxy",
    "log_switching_load_proxy",
    "const_input_ratio",
    # Operator mix fractions (8 primitive families)
    "frac_not_buf",
    "frac_and_nand",
    "frac_or_nor",
    "frac_xor_xnor",
    "frac_mux",
    "frac_aoi_oai",
    "frac_arith_mem",
    "frac_other",
    # Combinational logic depth distribution (unweighted gate levels)
    "max_comb_depth",
    "p99_endpoint_depth",
    "p95_endpoint_depth",
    "p90_endpoint_depth",
    "p75_endpoint_depth",
    "mean_endpoint_depth",
    "std_endpoint_depth",
    # Operator-weighted arrival delay distribution
    "max_weighted_delay",
    "p95_weighted_delay",
    "mean_weighted_delay",
    "std_weighted_delay",
    # Critical cone congestion / TNS predictors
    "crit_cone_frac_90pct",
    "crit_cone_frac_80pct",
    "log_crit_cone_nodes_90pct",
    "endpoint_near_crit_frac",
    # Fanout / capacitive load & Rent complexity predictors
    "max_fanout",
    "p99_fanout",
    "p95_fanout",
    "mean_fanout",
    "std_fanout",
    "high_fanout_gt8_frac",
    "high_fanout_gt32_count",
    "mean_fanin",
    # Target clock constraint conditioning
    "clock_period_ns",
    "delay_to_clock_ratio",
    # Switching-activity & glitch power physics features (Parker-McCluskey + optional VCD)
    "log_dyn_power_proxy",
    "log_glitch_power_proxy",
    "log_clock_power_proxy",
    "mean_toggle_rate",
    "p95_toggle_rate",
    "active_comb_frac",
    "max_glitch_skew",
    "p95_glitch_skew",
)


def _safe_quantile(arr: np.ndarray, q: float) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.quantile(arr, q))


def extract_global_features(
    sog: SOGGraph,
    clock_period_ns: float = 5.0,
    measured_toggle_rate: float | None = None,
) -> np.ndarray:
    """Extract a 56-dimensional structural + switching-activity PPA feature vector from a SOGGraph.

    Designed for both tabular surrogate models (LightGBM/XGBoost) and global
    conditioning vectors in the Direction-Aware GNN. If `measured_toggle_rate` (e.g., from
    a 100-cycle Verilator/Icarus VCD pass) is supplied, it rescales the vectorless activity proxy.
    """
    n = max(sog.num_nodes, 1)
    e = sog.num_edges
    tids = sog.node_type_ids

    counts = np.bincount(tids, minlength=len(NODE_TYPES)).astype(np.float64)
    n_pi = counts[NODE_TYPE_TO_ID["PI"]]
    n_po = counts[NODE_TYPE_TO_ID["PO"]]
    n_dff = counts[NODE_TYPE_TO_ID["DFF"]]
    n_comb = float(sog.num_nodes) - n_pi - n_po - n_dff
    n_comb_safe = max(n_comb, 1.0)

    # Gate-equivalent area & load-weighted switching proxies
    area_weights = np.array([OP_AREA_WEIGHT[name] for name in NODE_TYPES], dtype=np.float64)
    delay_weights = np.array([OP_DELAY_WEIGHT[name] for name in NODE_TYPES], dtype=np.float64)
    total_ge = float(np.dot(counts, area_weights))
    seq_ge = float(n_dff * OP_AREA_WEIGHT["DFF"])
    comb_ge = max(total_ge - seq_ge, 0.0)

    if sog.num_nodes > 0:
        node_delay_w = delay_weights[tids]
        switching_load = float(np.sum((1.0 + sog.fanout.astype(np.float64)) * (0.5 + node_delay_w)))
    else:
        switching_load = 0.0

    # Endpoint arrival profiles
    ep_mask = sog.is_endpoint
    if np.any(ep_mask):
        ep_depths = sog.fwd_depth[ep_mask]
        ep_wdelays = sog.weighted_fwd_delay[ep_mask]
    else:
        ep_depths = sog.fwd_depth
        ep_wdelays = sog.weighted_fwd_delay

    max_depth = float(np.max(ep_depths)) if ep_depths.size > 0 else 0.0
    max_wdelay = float(np.max(ep_wdelays)) if ep_wdelays.size > 0 else 0.0

    # Critical cone density (predicts TNS & post-route timing pressure)
    comb_mask = (tids != NODE_TYPE_TO_ID["PI"]) & (tids != NODE_TYPE_TO_ID["PO"]) & (tids != NODE_TYPE_TO_ID["DFF"])
    if np.any(comb_mask) and max_depth > 0.0:
        path_len = np.maximum(sog.fwd_depth[comb_mask] + sog.bwd_depth[comb_mask] - 1.0, 0.0)
        crit90 = int(np.sum(path_len >= 0.90 * max_depth))
        crit80 = int(np.sum(path_len >= 0.80 * max_depth))
        crit90_frac = crit90 / n_comb_safe
        crit80_frac = crit80 / n_comb_safe
    else:
        crit90 = 0
        crit90_frac = 0.0
        crit80_frac = 0.0

    if ep_depths.size > 0 and max_depth > 0.0:
        ep_near_crit = float(np.mean(ep_depths >= 0.85 * max_depth))
    else:
        ep_near_crit = 0.0

    fo = sog.fanout.astype(np.float64)
    fi = sog.fanin.astype(np.float64)

    clk = max(float(clock_period_ns), 1e-3)
    # Heuristic 45nm gate-level delay scale (~0.06ns per unit weighted level) for ratio feature
    delay_to_clk = (max_wdelay * 0.06) / clk

    # Vectorless switching-activity & glitch-power physics features
    if sog.toggle_rate.size == sog.num_nodes and sog.num_nodes > 0:
        tr = sog.toggle_rate.astype(np.float64)
        gs = sog.glitch_skew.astype(np.float64)
    else:
        tr = np.full(sog.num_nodes, 0.25, dtype=np.float64)
        gs = np.zeros(sog.num_nodes, dtype=np.float64)

    if measured_toggle_rate is not None and tr.size > 0:
        cur_mean = max(float(np.mean(tr)), 1e-4)
        tr = np.clip(tr * (float(measured_toggle_rate) / cur_mean), 0.0, 2.0)

    if sog.num_nodes > 0:
        node_area_w = area_weights[tids]
        dyn_power_proxy = float(np.sum(tr * (1.0 + fo) * np.maximum(node_area_w, 0.5))) / clk
        glitch_power_proxy = float(np.sum(gs * tr * (1.0 + fo))) / clk
        clock_power_proxy = float(n_dff * 4.5 + 0.1 * n_dff * np.log1p(n_dff)) / clk
        mean_tr = float(np.mean(tr))
        p95_tr = _safe_quantile(tr, 0.95)
        active_comb = float(np.mean(tr[comb_mask] > 0.15)) if np.any(comb_mask) else 0.0
        max_gs = float(np.max(gs))
        p95_gs = _safe_quantile(gs, 0.95)
    else:
        dyn_power_proxy = glitch_power_proxy = clock_power_proxy = 0.0
        mean_tr = p95_tr = active_comb = max_gs = p95_gs = 0.0

    feats = np.array(
        [
            np.log1p(sog.num_nodes),
            np.log1p(e),
            np.log1p(n_comb),
            np.log1p(n_dff),
            np.log1p(n_pi),
            np.log1p(n_po),
            e / float(n),
            n_dff / float(n),
            n_comb / max(n_dff, 1.0),
            (n_pi + n_po) / float(n),
            np.log1p(total_ge),
            np.log1p(comb_ge),
            np.log1p(seq_ge),
            np.log1p(switching_load),
            sog.const_input_count / float(max(e + sog.const_input_count, 1)),
            counts[NODE_TYPE_TO_ID["NOT_BUF"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["AND_NAND"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["OR_NOR"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["XOR_XNOR"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["MUX"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["AOI_OAI"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["ARITH_MEM"]] / n_comb_safe,
            counts[NODE_TYPE_TO_ID["OTHER"]] / n_comb_safe,
            max_depth,
            _safe_quantile(ep_depths, 0.99),
            _safe_quantile(ep_depths, 0.95),
            _safe_quantile(ep_depths, 0.90),
            _safe_quantile(ep_depths, 0.75),
            float(np.mean(ep_depths)) if ep_depths.size else 0.0,
            float(np.std(ep_depths)) if ep_depths.size else 0.0,
            max_wdelay,
            _safe_quantile(ep_wdelays, 0.95),
            float(np.mean(ep_wdelays)) if ep_wdelays.size else 0.0,
            float(np.std(ep_wdelays)) if ep_wdelays.size else 0.0,
            crit90_frac,
            crit80_frac,
            np.log1p(crit90),
            ep_near_crit,
            float(np.max(fo)) if fo.size else 0.0,
            _safe_quantile(fo, 0.99),
            _safe_quantile(fo, 0.95),
            float(np.mean(fo)) if fo.size else 0.0,
            float(np.std(fo)) if fo.size else 0.0,
            float(np.mean(fo > 8)) if fo.size else 0.0,
            float(np.sum(fo > 32)) if fo.size else 0.0,
            float(np.mean(fi)) if fi.size else 0.0,
            clk,
            delay_to_clk,
            np.log1p(dyn_power_proxy),
            np.log1p(glitch_power_proxy),
            np.log1p(clock_power_proxy),
            mean_tr,
            p95_tr,
            active_comb,
            max_gs,
            p95_gs,
        ],
        dtype=np.float32,
    )
    assert feats.shape == (len(FEATURE_NAMES),)
    return feats


def summarize_bottlenecks(sog: SOGGraph, top_k: int = 8) -> dict[str, Any]:
    """Generate a structured RTL-stage bottleneck report for Gemini RTL Rewriter prompts."""
    ep_indices = np.where(sog.is_endpoint)[0]
    if ep_indices.size == 0:
        ep_indices = np.arange(sog.num_nodes)

    order = ep_indices[np.argsort(-sog.weighted_fwd_delay[ep_indices])][:top_k]
    critical_endpoints = [
        {
            "node": sog.node_names[int(idx)],
            "op_type": NODE_TYPES[int(sog.node_type_ids[int(idx)])],
            "logic_levels": int(sog.fwd_depth[int(idx)]),
            "weighted_delay_proxy": round(float(sog.weighted_fwd_delay[int(idx)]), 2),
        }
        for idx in order
    ]

    fo_order = np.argsort(-sog.fanout)[:top_k]
    high_fanout_drivers = [
        {
            "node": sog.node_names[int(idx)],
            "op_type": NODE_TYPES[int(sog.node_type_ids[int(idx)])],
            "fanout": int(sog.fanout[int(idx)]),
        }
        for idx in fo_order
        if sog.fanout[int(idx)] > 4
    ]

    counts = {
        NODE_TYPES[i]: int(np.sum(sog.node_type_ids == i))
        for i in range(len(NODE_TYPES))
        if np.any(sog.node_type_ids == i)
    }
    return {
        "module": sog.module_name,
        "total_nodes": sog.num_nodes,
        "total_edges": sog.num_edges,
        "operator_counts": counts,
        "max_logic_levels": int(np.max(sog.fwd_depth)) if sog.num_nodes else 0,
        "max_weighted_delay_proxy": round(float(np.max(sog.weighted_fwd_delay)), 2) if sog.num_nodes else 0.0,
        "critical_endpoints": critical_endpoints,
        "high_fanout_drivers": high_fanout_drivers,
    }
