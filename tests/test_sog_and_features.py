"""Unit tests for Yosys SOG graph construction, STA-cut timing depths, and feature extraction."""

from __future__ import annotations

import numpy as np

from open_ppa.sog.features import FEATURE_NAMES, extract_global_features, summarize_bottlenecks
from open_ppa.sog.graph_builder import (
    NODE_FEATURE_DIM,
    NODE_TYPE_TO_ID,
    build_sog_from_yosys_json,
    classify_yosys_cell,
)


def _make_sample_yosys_sequential_json() -> dict:
    """Synthetic flattened sequential circuit with a feedback loop through a DFF:
       PI:a -> XOR -> AND -> DFF(D) ; DFF(Q) -> NOT -> OR(with PI:b) -> PO:y
       AND also feedback: DFF(Q) -> XOR (tests sequential loop cutting!)
       Clock net = 2 (wired to DFF.C) -> must be excluded from combinational data edges.
    """
    return {
        "modules": {
            "demo_seq": {
                "attributes": {"top": "00000000000000000000000000000001"},
                "ports": {
                    "clk": {"direction": "input", "bits": [2]},
                    "a": {"direction": "input", "bits": [3]},
                    "b": {"direction": "input", "bits": [4]},
                    "y": {"direction": "output", "bits": [10]},
                },
                "cells": {
                    "c_xor": {
                        "type": "$_XOR_",
                        "port_directions": {"A": "input", "B": "input", "Y": "output"},
                        "connections": {"A": [3], "B": [7], "Y": [5]},
                    },
                    "c_and": {
                        "type": "$_AND_",
                        "port_directions": {"A": "input", "B": "input", "Y": "output"},
                        "connections": {"A": [5], "B": ["1"], "Y": [6]},
                    },
                    "c_dff": {
                        "type": "$_DFF_P_",
                        "port_directions": {"C": "input", "D": "input", "Q": "output"},
                        "connections": {"C": [2], "D": [6], "Q": [7]},
                    },
                    "c_not": {
                        "type": "$_NOT_",
                        "port_directions": {"A": "input", "Y": "output"},
                        "connections": {"A": [7], "Y": [8]},
                    },
                    "c_or": {
                        "type": "$_OR_",
                        "port_directions": {"A": "input", "B": "input", "Y": "output"},
                        "connections": {"A": [8], "B": [4], "Y": [10]},
                    },
                },
            }
        }
    }


def test_classify_yosys_cell_taxonomy() -> None:
    assert classify_yosys_cell("$_DFF_PP0_") == "DFF"
    assert classify_yosys_cell("$_SDFFE_PN0P_") == "DFF"
    assert classify_yosys_cell("$_NOT_") == "NOT_BUF"
    assert classify_yosys_cell("$_NAND_") == "AND_NAND"
    assert classify_yosys_cell("$_ORNOT_") == "OR_NOR"
    assert classify_yosys_cell("$_XNOR_") == "XOR_XNOR"
    assert classify_yosys_cell("$_MUX4_") == "MUX"
    assert classify_yosys_cell("$_AOI3_") == "AOI_OAI"
    assert classify_yosys_cell("$mem_v2") == "ARITH_MEM"


def test_sog_sequential_cut_and_timing_depth() -> None:
    sog = build_sog_from_yosys_json(_make_sample_yosys_sequential_json())
    assert sog.module_name == "demo_seq"
    assert not sog.had_comb_cycle
    # Clock net 2 must be detected and excluded from data PI nodes
    assert 2 in sog.clock_nets
    assert "PI:clk" not in sog.node_names
    # Constant "1" input on c_and.B must be counted
    assert sog.const_input_count == 1
    assert sog.node_features.shape == (sog.num_nodes, NODE_FEATURE_DIM)

    name_to_idx = {name: i for i, name in enumerate(sog.node_names)}
    # Path 1: (PI:a or DFF:Q) -> c_xor (depth 1) -> c_and (depth 2) -> c_dff (endpoint depth 2)
    assert sog.fwd_depth[name_to_idx["c_xor"]] == 1.0
    assert sog.fwd_depth[name_to_idx["c_and"]] == 2.0
    assert sog.fwd_depth[name_to_idx["c_dff"]] == 2.0
    # Path 2: DFF:Q (launch 0) -> c_not (depth 1) -> c_or (depth 2) -> PO:y (endpoint depth 2)
    assert sog.fwd_depth[name_to_idx["c_not"]] == 1.0
    assert sog.fwd_depth[name_to_idx["c_or"]] == 2.0
    assert sog.fwd_depth[name_to_idx["PO:y"]] == 2.0

    # Weighted delay of XOR+AND path must exceed NOT+OR path (XOR weight 1.75 > NOT weight 0.55)
    assert sog.weighted_fwd_delay[name_to_idx["c_dff"]] > sog.weighted_fwd_delay[name_to_idx["PO:y"]]

    # DFF acts as both startpoint (Q) and endpoint (D)
    assert bool(sog.is_startpoint[name_to_idx["c_dff"]])
    assert bool(sog.is_endpoint[name_to_idx["c_dff"]])
    assert sog.node_type_ids[name_to_idx["c_dff"]] == NODE_TYPE_TO_ID["DFF"]


def test_global_features_and_bottlenecks() -> None:
    sog = build_sog_from_yosys_json(_make_sample_yosys_sequential_json())
    assert sog.node_features.shape == (sog.num_nodes, 27)
    assert sog.signal_prob.shape == (sog.num_nodes,)
    assert sog.toggle_rate.shape == (sog.num_nodes,)
    assert sog.glitch_skew.shape == (sog.num_nodes,)
    assert np.all((sog.signal_prob >= 0.0) & (sog.signal_prob <= 1.0))

    feats = extract_global_features(sog, clock_period_ns=4.0)
    assert feats.shape == (len(FEATURE_NAMES),)
    assert len(FEATURE_NAMES) == 56
    assert np.all(np.isfinite(feats))
    # max_comb_depth feature should be 2.0
    assert feats[FEATURE_NAMES.index("max_comb_depth")] == 2.0
    assert feats[FEATURE_NAMES.index("clock_period_ns")] == 4.0
    assert feats[FEATURE_NAMES.index("log_dyn_power_proxy")] > 0.0

    # Dynamic VCD toggle rate rescaling increases dynamic power proxy monotonically
    feats_hi = extract_global_features(sog, clock_period_ns=4.0, measured_toggle_rate=0.8)
    assert feats_hi[FEATURE_NAMES.index("log_dyn_power_proxy")] > feats[FEATURE_NAMES.index("log_dyn_power_proxy")]

    summary = summarize_bottlenecks(sog, top_k=3)
    assert summary["module"] == "demo_seq"
    assert summary["max_logic_levels"] == 2
    assert len(summary["critical_endpoints"]) >= 2
    assert summary["critical_endpoints"][0]["node"] == "c_dff"
