"""CLI for hierarchical PPA prediction on large RISC-V / SoC RTL (e.g., XiangShan Kunminghu-v3).

Example (after running `make verilog` in OpenXiangShan/XiangShan `kunminghu-v3` -> `build/rtl/`):
    python scripts/predict_kunminghu.py \
        --rtl-dir /path/to/XiangShan/build/rtl \
        --top XSCore \
        --pdk asap7 \
        --clock-ns 0.35 \
        --gnn-ckpt /content/drive/MyDrive/OpenPPA_Workspace/checkpoints/ft_asap7_7nm_gnn.pt \
        --out-json kmhv3_ppa_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from open_ppa.dse.explorer import EnsembleSurrogate
from open_ppa.models import TabularPPASurrogate
from open_ppa.models.gnn_surrogate import GNNPPASurrogate
from open_ppa.sog import predict_hierarchical_ppa


def main() -> None:
    parser = argparse.ArgumentParser(description="Hierarchical RTL-stage PPA predictor for large cores (Kunminghu-v3, Ibex, SoCs)")
    parser.add_argument("--rtl-dir", type=Path, help="Directory of .sv/.v files (e.g., XiangShan/build/rtl)")
    parser.add_argument("--rtl-files", nargs="*", type=Path, default=[], help="Explicit list of .sv/.v files")
    parser.add_argument("--top", type=str, required=True, help="Top module name (e.g., XSCore, XSTop, ibex_core)")
    parser.add_argument("--pdk", type=str, default="asap7", choices=["asap7", "nangate45", "sky130"])
    parser.add_argument("--clock-ns", type=float, default=0.5, help="Target clock period in ns (e.g., 0.33 for 3 GHz)")
    parser.add_argument("--max-nodes", type=int, default=25000, help="Auto-partition threshold per logic submodule")
    parser.add_argument("--gnn-ckpt", type=Path, required=True, help="Path to trained GNNPPASurrogate .pt checkpoint")
    parser.add_argument("--tab-ckpt", type=Path, default=None, help="Optional TabularPPASurrogate .pkl for stacking")
    parser.add_argument("--include-dir", action="append", type=Path, default=[], help="SystemVerilog include dirs")
    parser.add_argument("--slang", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    rtl_files = list(args.rtl_files)
    if args.rtl_dir:
        for ext in ("*.sv", "*.v"):
            rtl_files.extend(sorted(args.rtl_dir.rglob(ext)))
    if not rtl_files:
        raise SystemExit("Error: Provide --rtl-dir or --rtl-files with at least one .v/.sv file.")

    gnn = GNNPPASurrogate.load(args.gnn_ckpt)
    if args.tab_ckpt and args.tab_ckpt.exists():
        tab = TabularPPASurrogate.load(args.tab_ckpt)
        surrogate = EnsembleSurrogate([tab, gnn], weights=[0.45, 0.55])
    else:
        surrogate = gnn

    report = predict_hierarchical_ppa(
        rtl_files=rtl_files,
        surrogate=surrogate,
        top_module=args.top,
        pdk=args.pdk,
        clock_period_ns=args.clock_ns,
        max_nodes_per_block=args.max_nodes,
        include_dirs=args.include_dir,
        use_slang=args.slang,
    )

    print(
        f"\n=== Hierarchical PPA Report: {report.top_module} ({report.pdk}, frontend={report.frontend_used}) ===\n"
        f"Total Area:   {report.total_area_um2:,.1f} um^2  (Logic: {report.logic_area_um2:,.1f} | SRAM: {report.sram_area_um2:,.1f}, {report.total_sram_kbits:.1f} Kb across {report.total_sram_macros} macros)\n"
        f"Total Power:  {report.total_power_mw:.3f} mW  (Logic: {report.logic_power_mw:.3f} | SRAM: {report.sram_power_mw:.3f})\n"
        f"Core Timing:  {report.estimated_core_arrival_ns:.4f} ns  (Worst Block: {report.worst_block_arrival_ns:.4f} ns + Wire Margin: {report.interconnect_margin_ns:.4f} ns) -> Est. Fmax: {report.estimated_fmax_ghz:.2f} GHz\n"
        f"Critical Path Block: {report.critical_block}\n"
        f"Logic Hierarchy: {report.total_logic_instances} instances across {report.unique_logic_modules} unique logic modules\n"
    )

    print("Top Area/Timing Logic Blocks:")
    for b in report.logic_blocks[:10]:
        print(
            f"  - {b.module_name:32s} x{b.instance_count:<3d} | nodes={b.sog_nodes:5d} depth={b.sog_max_depth:2d} "
            f"| area={b.total_area_um2:8.1f} um^2 | AT={b.pred_arrival_ns:.4f} ns | pwr={b.total_power_mw:.4f} mW"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report -> {args.out_json}")


if __name__ == "__main__":
    main()
