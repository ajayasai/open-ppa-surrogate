"""Tests for CircuitNet 3.0 loader, OpenSTA/Yosys parsers, GNN module syntax, and Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat

from open_ppa.data.circuitnet_loader import (
    discover_circuitnet_samples,
    infer_source_group,
    parse_power_summary,
)
from open_ppa.eda.activity_profiler import parse_vcd_toggle_rate
from open_ppa.eda.openroad_oracle import parse_abc_delay_ns, parse_opensta_reports, parse_yosys_stat

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_parse_yosys_and_opensta_reports() -> None:
    yosys_out = """
=== mac_w8_p1_u ===
   Number of wires:                245
   Number of cells:                184
   Chip area for module '\\mac_w8_p1_u': 412.752000
"""
    area, cells = parse_yosys_stat(yosys_out)
    assert abs(area - 412.752) < 1e-4
    assert cells == 184
    assert abs(parse_abc_delay_ns("ABC: Area = 412.75 Delay =  1432.50 ps") - 1.4325) < 1e-5

    sta_out = """
Startpoint: a_reg[0] (rising edge-triggered flip-flop clocked by core_clk)
Endpoint: acc_reg[15] (rising edge-triggered flip-flop clocked by core_clk)
   1.9230   data arrival time
   4.9500   data required time
   3.0270   slack (MET)

wns max -0.1250
tns max -1.4500
Group                  Internal  Switching    Leakage      Total
                          Power      Power      Power      Power (Watts)
----------------------------------------------------------------
Total                  1.10e-04   2.40e-04   5.00e-06   3.55e-04 100.0%
Design area 418 u^2 50% utilization.
"""
    parsed = parse_opensta_reports(sta_out, clock_period_ns=5.0)
    assert parsed["area_um2"] == 418.0
    assert abs(parsed["wns_ns"] - (-0.125)) < 1e-6
    assert abs(parsed["tns_ns"] - (-1.45)) < 1e-6
    assert abs(parsed["arrival_time_ns"] - 1.923) < 1e-6
    assert abs(parsed["total_power_mw"] - 0.355) < 1e-5
    assert "Startpoint:" in parsed["critical_path_text"]


def test_circuitnet_loader_and_power_parser(tmp_path: Path) -> None:
    assert infer_source_group("aes_core_aug12") == "aes_core"
    assert infer_source_group("2486_axi_traffic_gen_v2_0_randgen") == "axi_traffic_gen_v2_0_randgen"
    assert infer_source_group("1204_arbiter_IN_node.e6") == "arbiter_IN_node"
    assert abs(parse_power_summary("Total Power = 2.5e-03 W") - 2.5) < 1e-6
    assert abs(parse_power_summary("Total Power : 4.2 mW") - 4.2) < 1e-6
    assert abs(parse_power_summary("Total Power:                 1.74020673") - 1.74020673) < 1e-6

    # Test 1: Flat summary schema
    flat_root = tmp_path / "flat"
    rtl_dir = flat_root / "dataset" / "RTL"
    final_dir = flat_root / "dataset" / "Final"
    rtl_dir.mkdir(parents=True)
    final_dir.mkdir(parents=True)

    for did, area, at, pwr in (
        ("spi_ctrl", 850.0, 2.1, "1.2e-03"),
        ("spi_ctrl_aug1", 910.0, 2.3, "1.4e-03"),
    ):
        (rtl_dir / f"{did}.v").write_text(f"module {did}(input a, output y); assign y = a; endmodule\n")
        ddir = final_dir / did
        ddir.mkdir()
        (ddir / "feature.json").write_text(json.dumps({"area": area, "AT": at, "WNS": 5.0 - at, "clock_period": 5.0}))
        (ddir / "power_summary.txt").write_text(f"Total 0.4e-03 0.7e-03 0.1e-03 {pwr} 100.0%\n")

    samples = discover_circuitnet_samples(flat_root)
    assert len(samples) == 2
    assert {s.source_group for s in samples} == {"spi_ctrl"}
    assert abs(samples[0].total_power_mw - 1.2) < 1e-5

    # Test 2: Live CircuitNet 3.0 nested per-instance feature.json + final_netlist.v schema
    cn3_root = tmp_path / "cn3" / "circuitNetv3" / "dataset"
    (cn3_root / "RTL").mkdir(parents=True)
    d3 = cn3_root / "Final" / "2486_axi_randgen"
    d3.mkdir(parents=True)
    (cn3_root / "RTL" / "2486.axi_randgen.clk.v").write_text("module axi_randgen(input clk, input a, output y); assign y = a; endmodule\n")
    (d3 / "power_summary.txt").write_text("Total Power:                 1.74020673\n")
    (d3 / "feature.json").write_text(
        json.dumps(
            {
                "U1": {
                    "InstName": "U1",
                    "cellName": "NOR2X4",
                    "outputPin": "Y",
                    "driveStrength": "4",
                    "Delay (pos_rise pos_fall neg_rise neg_fall) Pin:A->Y": "N/A N/A 0.028300 0.026100",
                },
                "U2": {
                    "InstName": "U2",
                    "cellName": "INVX2",
                    "outputPin": "Y",
                    "driveStrength": "2",
                    "Delay (pos_rise pos_fall neg_rise neg_fall) Pin:A->Y": "0.015000 0.018000 N/A N/A",
                },
            }
        )
    )
    (d3 / "final_netlist.v").write_text(
        "module axi_randgen(clk, a, y);\n  NOR2X4 U1 (.A(a), .B(a), .Y(n1));\n  INVX2 U2 (.A(n1), .Y(y));\nendmodule\n"
    )
    cn3_samples = discover_circuitnet_samples(tmp_path / "cn3")
    assert len(cn3_samples) == 1
    assert cn3_samples[0].source_group == "axi_randgen"
    assert cn3_samples[0].clock_port == "clk"
    assert abs(cn3_samples[0].arrival_time_ns - (0.0283 + 0.0180)) < 1e-5
    assert abs(cn3_samples[0].total_power_mw - 1.74020673) < 1e-5
    assert cn3_samples[0].area_um2 > 0.0
    assert cn3_samples[0].endpoint_at_quantiles is not None
    assert len(cn3_samples[0].endpoint_at_quantiles) == 4
    assert abs(cn3_samples[0].endpoint_at_quantiles[3] - cn3_samples[0].arrival_time_ns) < 1e-5


def test_vcd_toggle_rate_parser() -> None:
    sample_vcd = """
$var wire 1 ! clk $end
$var wire 4 " data $end
$enddefinitions $end
#0
0!
b0000 "
#5
1!
b1010 "
#10
0!
b1111 "
"""
    prof = parse_vcd_toggle_rate(sample_vcd, cycles=2)
    # 1! toggled 2x, data toggled 2 bits (0000->1010) + 2 bits (1010->1111) = 4 bits -> total 6 toggles over 5 bits * 2 cycles
    assert prof.total_bit_toggles == 6
    assert prof.total_tracked_bits == 5
    assert abs(prof.mean_toggle_per_cycle - 0.6) < 1e-6


def test_gnn_surrogate_syntax_and_colab_notebook_validity() -> None:
    gnn_src = (REPO_ROOT / "src" / "open_ppa" / "models" / "gnn_surrogate.py").read_text(encoding="utf-8")
    ast.parse(gnn_src)

    nb_path = REPO_ROOT / "notebooks" / "OpenPPA_Colab_Ultra.ipynb"
    assert nb_path.exists(), "Colab notebook not found"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells):
        # Strip Colab `!` shell magics before Python AST check
        cleaned_lines = [
            f"# {line}" if line.lstrip().startswith("!") else line
            for line in cell.source.splitlines()
        ]
        ast.parse("\n".join(cleaned_lines), filename=f"colab_cell_{idx}")
