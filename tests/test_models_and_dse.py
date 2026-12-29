"""Unit tests for surrogate models, hardware metrics, Pareto DSE, benchmarks, and Gemini rewriter."""

from __future__ import annotations

import numpy as np

from open_ppa.data.dataset import PPADatasetSample, PPATargetScaler, group_train_val_test_split
from open_ppa.data.rtl_benchmarks import generate_benchmark_suite
from open_ppa.dse.explorer import EnsembleSurrogate, TwoTierDSEExplorer
from open_ppa.dse.gemini_rewriter import build_rtl_optimization_prompt, extract_verilog_blocks
from open_ppa.dse.pareto import pareto_front_mask, rank_candidates_utopia
from open_ppa.models.metrics import evaluate_ppa_predictions, spearman_rank_corr, top_k_recall
from open_ppa.models.tabular_surrogate import TabularPPASurrogate
from open_ppa.sog.features import extract_global_features
from open_ppa.sog.graph_builder import build_sog_from_yosys_json


def _make_synthetic_chain_sog(depth: int, width_factor: int = 1):
    """Build a synthetic combinational chain of `depth` gates x `width_factor` lanes in Yosys JSON."""
    ports = {"a": {"direction": "input", "bits": []}, "y": {"direction": "output", "bits": []}}
    cells = {}
    next_net = 2
    for lane in range(width_factor):
        prev_net = next_net
        next_net += 1
        ports["a"]["bits"].append(prev_net)
        for d in range(depth):
            out_net = next_net
            next_net += 1
            ctype = "$_XOR_" if (d % 2 == 0) else "$_AND_"
            cells[f"g_{lane}_{d}"] = {
                "type": ctype,
                "port_directions": {"A": "input", "B": "input", "Y": "output"},
                "connections": {"A": [prev_net], "B": [prev_net], "Y": [out_net]},
            }
            prev_net = out_net
        ports["y"]["bits"].append(prev_net)
    return build_sog_from_yosys_json({"modules": {f"chain_d{depth}_w{width_factor}": {"ports": ports, "cells": cells}}})


def _build_mock_dataset(n_groups: int = 12) -> list[PPADatasetSample]:
    rng = np.random.default_rng(7)
    samples: list[PPADatasetSample] = []
    for g in range(n_groups):
        for variant in range(3):
            depth = 2 + g + variant
            width = 1 + (g % 4)
            sog = _make_synthetic_chain_sog(depth=depth, width_factor=width)
            feats = extract_global_features(sog, clock_period_ns=5.0)
            # Physically realistic monotonic PPA response with mild noise
            area = 12.0 * sog.num_nodes * (1.0 + 0.03 * rng.standard_normal())
            arrival = 0.14 * float(np.max(sog.weighted_fwd_delay)) + 0.05
            power = 0.008 * area * (1.0 + 0.05 * depth)
            targets = np.array([max(area, 1.0), max(arrival, 0.05), max(power, 0.01)], dtype=np.float32)
            samples.append(
                PPADatasetSample(
                    design_id=f"grp{g}_v{variant}",
                    source_group=f"family_{g}",
                    sog=sog,
                    global_features=feats,
                    targets=targets,
                )
            )
    return samples


def test_target_scaler_roundtrip() -> None:
    y = np.array([[50.0, 0.5, 0.02], [50000.0, 4.2, 18.5], [1200.0, 1.8, 0.9]], dtype=np.float32)
    scaler = PPATargetScaler(log_transform=True).fit(y)
    y_back = scaler.inverse_transform(scaler.transform(y))
    assert np.allclose(y, y_back, rtol=1e-4)

    restored = PPATargetScaler.from_state_dict(scaler.state_dict())
    assert np.allclose(restored.inverse_transform(scaler.transform(y)), y, rtol=1e-4)


def test_group_split_has_zero_leakage() -> None:
    samples = _build_mock_dataset(n_groups=10)
    tr, va, te = group_train_val_test_split(samples, train_frac=0.6, val_frac=0.2, seed=123)
    assert len(tr) + len(va) + len(te) == len(samples)
    g_tr = {s.source_group for s in tr}
    g_va = {s.source_group for s in va}
    g_te = {s.source_group for s in te}
    assert g_tr.isdisjoint(g_va)
    assert g_tr.isdisjoint(g_te)
    assert g_va.isdisjoint(g_te)


def test_metrics_rank_and_topk() -> None:
    yt = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    yp = np.array([1.1, 1.9, 3.2, 3.8, 5.1, 6.2])
    assert spearman_rank_corr(yt, yp) > 0.99
    assert top_k_recall(yt, yp, k=3) == 1.0
    rep = evaluate_ppa_predictions(
        np.column_stack([yt, yt * 2, yt * 0.5]),
        np.column_stack([yp, yp * 2, yp * 0.5]),
        top_k=3,
    )
    assert rep["area_um2"]["r2"] > 0.98
    assert rep["arrival_time_ns"]["spearman_rho"] > 0.99


def test_pareto_and_constrained_utopia() -> None:
    pts = np.array(
        [
            [10.0, 5.0, 2.0],  # Pareto (low area)
            [20.0, 1.5, 3.0],  # Pareto (fast, meets 2.0ns constraint)
            [25.0, 6.0, 4.0],  # Dominated by row 0
            [15.0, 3.0, 1.0],  # Pareto (low power)
        ]
    )
    mask = pareto_front_mask(pts)
    assert mask.tolist() == [True, True, False, True]

    # With hard arrival constraint <= 2.0ns, row 1 MUST rank #1
    order = rank_candidates_utopia(pts, max_constraints=(None, 2.0, None))
    assert int(order[0]) == 1


def test_surrogate_ensemble_and_two_tier_dse() -> None:
    samples = _build_mock_dataset(n_groups=12)
    tr, _, te = group_train_val_test_split(samples, train_frac=0.65, val_frac=0.10, seed=42)

    m1 = TabularPPASurrogate(backend="numpy_ridge", n_ensemble=4, seed=1).fit(tr)
    m2 = TabularPPASurrogate(backend="numpy_ridge", n_ensemble=4, seed=2).fit(tr)
    ens = EnsembleSurrogate([m1, m2]).fit_weights(tr)
    assert ens.weights.shape == (2, 3)
    assert np.allclose(np.sum(ens.weights, axis=0), 1.0)

    preds, stds = ens.predict(te)
    assert preds.shape == (len(te), 3)
    assert stds.shape == (len(te), 3)
    y_true = np.stack([s.targets for s in te], axis=0)
    rep = evaluate_ppa_predictions(y_true, preds, top_k=3)
    # Surrogate should achieve high rank correlation even on unseen circuit groups
    assert rep["area_um2"]["spearman_rho"] > 0.85
    assert rep["arrival_time_ns"]["spearman_rho"] > 0.85

    explorer = TwoTierDSEExplorer(ens, exploration_ratio=0.25)
    summary = explorer.screen_and_select(te, eda_budget_k=3, oracle_fn=lambda s: s.targets)
    assert summary.total_candidates_screened == len(te)
    assert summary.eda_runs_executed == 3
    assert summary.screening_compression_x >= 1.0
    selected = [c for c in summary.candidates if c.selected_for_eda]
    assert len(selected) == 3
    assert all(c.true_area_um2 is not None for c in selected)


def test_benchmark_suite_and_gemini_rewriter_helpers() -> None:
    compact = generate_benchmark_suite(compact=True)
    full = generate_benchmark_suite(compact=False)
    assert len(compact) >= 20
    assert len(full) >= 65
    families = {s.source_group for s in full}
    assert families == {
        "mac_pipeline",
        "fir_filter",
        "alu_unit",
        "dot_product_tree",
        "barrel_shifter",
        "crc_engine",
    }
    for spec in compact:
        assert f"module {spec.top_module}" in spec.verilog_code
        assert "endmodule" in spec.verilog_code

    sog = _make_synthetic_chain_sog(depth=6, width_factor=2)
    prompt = build_rtl_optimization_prompt(compact[0].verilog_code, sog, num_variants=3)
    assert "Simple Operator Graph" in prompt
    assert compact[0].top_module in prompt

    fake_llm_reply = """
Here are two variants:
```verilog
// VARIANT_STRATEGY: balanced_tree
module foo(input a, output y);
  assign y = a;
endmodule
```
```systemverilog
// VARIANT_STRATEGY: retimed_mux
module foo(input a, output y);
  assign y = ~(~a);
endmodule
```
"""
    blocks = extract_verilog_blocks(fake_llm_reply)
    assert len(blocks) == 2
    assert blocks[0][0] == "balanced_tree"
    assert blocks[1][0] == "retimed_mux"
