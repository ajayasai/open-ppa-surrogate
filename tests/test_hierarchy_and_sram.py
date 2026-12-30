"""Unit tests for yosys-slang frontend flags, SRAM macro modeling, and hierarchical core partitioning."""

from __future__ import annotations

from pathlib import Path

from open_ppa.sog.hierarchy_runner import analyze_hierarchy_from_json
from open_ppa.sog.sram_macros import estimate_sram_macro_ppa, is_sram_module, parse_sram_geometry
from open_ppa.sog.yosys_runner import _build_read_commands


def test_sram_detection_geometry_and_scaling() -> None:
    assert is_sram_module("SRAMTemplate_ICache_512x256_1rw")
    assert is_sram_module("fakeram7_256x64")
    assert is_sram_module("custom_mem", {"SETS": "128", "DATA_WIDTH": "64"})
    assert not is_sram_module("KMHv3_IntAlu64")

    g1 = parse_sram_geometry("SRAMTemplate_DCache_512x256_1r1w")
    assert g1.depth == 512 and g1.width == 256 and g1.ports == "1r1w"
    assert g1.total_bits == 512 * 256

    # Yosys binary parameter strings (256 = 0b100000000, 64 = 0b1000000)
    g2 = parse_sram_geometry("SRAMTemplate_generic", {"SETS": "0000000100000000", "DATA_WIDTH": "0000000001000000", "WAYS": 4})
    assert g2.depth == 256 and g2.width == 64 and g2.banks == 4

    # 7nm ASAP7 SRAM must be much smaller and faster than 45nm NanGate45 SRAM
    ppa_7nm = estimate_sram_macro_ppa("u_dc", g1, pdk="asap7", clock_period_ns=0.5)
    ppa_45nm = estimate_sram_macro_ppa("u_dc", g1, pdk="nangate45", clock_period_ns=2.0)
    assert ppa_7nm.area_um2 < ppa_45nm.area_um2 / 10.0
    assert ppa_7nm.access_time_ns < ppa_45nm.access_time_ns
    assert ppa_7nm.total_power_mw > 0.0


def test_hierarchical_partitioning_with_srams_and_repeated_lanes() -> None:
    mock_hier = {
        "modules": {
            "KMHv3_Core": {
                "attributes": {"top": "00000000000000000000000000000001"},
                "cells": {
                    "u_ic": {"type": "SRAMTemplate_512x256_1rw", "connections": {}},
                    "u_dc": {"type": "SRAMTemplate_512x256_1r1w", "connections": {}},
                    "u_alu0": {"type": "IntAlu64", "connections": {}},
                    "u_alu1": {"type": "IntAlu64", "connections": {}},
                    "u_alu2": {"type": "IntAlu64", "connections": {}},
                    "u_alu3": {"type": "IntAlu64", "connections": {}},
                    "u_vec0": {"type": "VecLane", "connections": {}},
                    "u_vec1": {"type": "VecLane", "connections": {}},
                },
            },
            "IntAlu64": {
                "cells": {f"g{i}": {"type": "$add"} for i in range(4)},
            },
            "VecLane": {
                "cells": {f"m{i}": {"type": "$mul"} for i in range(2)},
            },
        }
    }
    top, logic_counts, srams, sram_types = analyze_hierarchy_from_json(mock_hier, pdk="asap7")
    assert top == "KMHv3_Core"
    assert logic_counts == {"IntAlu64": 4, "VecLane": 2}
    assert len(srams) == 2
    assert "SRAMTemplate_512x256_1rw" in sram_types
    assert "SRAMTemplate_512x256_1r1w" in sram_types


def test_slang_read_command_generation(tmp_path: Path) -> None:
    sv = tmp_path / "XSCore.sv"
    sv.write_text("module XSCore; endmodule\n")
    cli_extra, lines = _build_read_commands(
        rtl_paths=[sv],
        top_module="XSCore",
        include_dirs=[tmp_path],
        defines={"ASIC": "1"},
        use_slang=True,
        blackbox_modules=["SRAMTemplate_512x256_1rw"],
    )
    assert cli_extra == ["-m", "slang"]
    assert lines[0].startswith("read_slang ")
    assert "--top XSCore" in lines[0]
    assert "-DSYNTHESIS=1" in lines[0]
    assert "--keep-hierarchy" in lines[0]
    assert "--ignore-unknown-modules" not in lines[0]
    assert "setattr -mod -set blackbox 1 SRAMTemplate_512x256_1rw" in lines

    # Native built-in slang (Yosys 0.67+ / OSS CAD Suite) passes NO `-m` flag
    cli_builtin, lines_builtin = _build_read_commands(
        rtl_paths=[sv],
        top_module="XSCore",
        include_dirs=[tmp_path],
        defines=None,
        use_slang=True,
        slang_plugin="builtin",
    )
    assert cli_builtin == []
    assert lines_builtin[0].startswith("read_slang ")
