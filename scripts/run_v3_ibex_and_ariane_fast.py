"""Fast Verification of:
1. 3-tier IEEE 1800-2017 SystemVerilog frontend (`read_slang` / `sv2v+read_verilog` / `read_verilog -sv`)
   on REAL upstream `lowRISC Ibex` (`ORFS flow/designs/src/ibex_sv`, 22 `.sv` files with `ibex_pkg.sv`),
   validated end-to-end against OpenROAD 26Q4 + OpenSTA (`ASAP7` 7nm).
2. 8-core parallel submodule SOG extraction speedup on real 64-bit `OpenHW CVA6 / Ariane136`
   (36 unique logic modules + 25 SRAM macros = 533 Kb).
"""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

from open_ppa.data import group_train_val_test_split
from open_ppa.dse.explorer import EnsembleSurrogate
from open_ppa.eda import OpenROADOracle
from open_ppa.models import TabularPPASurrogate
from open_ppa.models.gnn_surrogate import GNNPPASurrogate
from open_ppa.sog import predict_hierarchical_ppa, yosys_slang_available
from open_ppa.sog.yosys_runner import _resolve_slang_plugin, sv2v_available


def _ordered_asap7_libs(asap7_dir: Path) -> list[Path]:
    libs = sorted(p for p in asap7_dir.glob("*.lib") if not p.name.startswith("_openppa_"))
    priority = ("INVBUF", "SIMPLE", "AO", "OA", "SEQ")

    def _rank(p: Path) -> tuple[int, str]:
        up = p.name.upper()
        for i, key in enumerate(priority):
            if f"_{key}_" in up:
                return (i, p.name)
        return (len(priority), p.name)

    return sorted(libs, key=_rank)


def main() -> None:
    drive_root = Path("/content/drive/MyDrive/OpenPPA_Workspace")
    ckpt_dir = drive_root / "checkpoints"
    cache_dir = drive_root / "sog_cache"
    asap7_dir = Path("/content/eda_tools/pdk/asap7")

    slang_mode = _resolve_slang_plugin("yosys")
    has_sv2v = sv2v_available()
    print(f"Frontend check | read_slang={slang_mode} (avail={yosys_slang_available()}) | sv2v={has_sv2v} ({shutil.which('sv2v')})", flush=True)

    # Load v3 7nm Foundation Surrogate from Drive cache
    with (cache_dir / "dataset_asap7_v3_real.pkl").open("rb") as f:
        asap7_v3_samples = pickle.load(f)
    tr_v3, va_v3, _ = group_train_val_test_split(asap7_v3_samples, train_frac=0.72, val_frac=0.14, seed=42)
    m_lgb = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(tr_v3)
    m_xgb = TabularPPASurrogate(backend="xgboost", n_ensemble=5, seed=42).fit(tr_v3)
    gnns = [GNNPPASurrogate.load(ckpt_dir / f"asap7_v3_gnn_s{s}.pt") for s in (42, 137, 2026)]
    surrogate_v3 = EnsembleSurrogate([m_lgb, m_xgb, *gnns]).fit_weights(va_v3)

    asap7_libs = _ordered_asap7_libs(asap7_dir)
    asap7_lefs = sorted(asap7_dir.glob("*.lef"), key=lambda p: (0 if "tech" in p.name.lower() else 1, p.name))
    oracle_7nm = OpenROADOracle(liberty_files=asap7_libs, lef_files=asap7_lefs, pdk_name="asap7", allow_abc_fallback=False)

    orfs_dir = Path("/content/orfs_sparse")
    if not (orfs_dir / "flow" / "designs" / "src" / "ibex_sv").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git", str(orfs_dir)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(orfs_dir), "sparse-checkout", "set",
             "flow/designs/src/ibex_sv", "flow/designs/asap7/ibex", "flow/designs/src/ariane136"],
            check=True,
        )

    # -------------------------------------------------------------------------
    # 1. Real Upstream lowRISC Ibex SystemVerilog Core (`ibex_sv`)
    # -------------------------------------------------------------------------
    ibex_dir = orfs_dir / "flow" / "designs" / "src" / "ibex_sv"
    all_ib_files = sorted(p for p in ibex_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".sv", ".v"))
    print("ORFS ibex_sv files:", [p.name for p in all_ib_files], flush=True)
    ib_files = [
        p for p in all_ib_files
        if not any(tok in p.name.lower() for tok in ("_tb", "tracer", "fpga", "latch", "ibex_top"))
    ]
    # Keep single register file implementation (`ibex_register_file_ff.sv`) if multiple exist
    ib_files = [p for p in ib_files if "register_file_fpga" not in p.name and "register_file_latch" not in p.name]
    ib_incs = sorted({p.parent for p in ibex_dir.rglob("*.svh")} | {ibex_dir})

    ibex_res: dict = {}
    try:
        t0 = time.perf_counter()
        ib_rep = predict_hierarchical_ppa(
            rtl_files=ib_files,
            surrogate=surrogate_v3,
            top_module="ibex_core",
            pdk="asap7",
            clock_period_ns=1.0,
            max_nodes_per_block=25000,
            include_dirs=ib_incs,
            use_slang="auto",
            work_dir=Path("/content/tmp_v3_ibex_sv2v_hier"),
        )
        ib_pred_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        ib_lbl = oracle_7nm.evaluate(
            ib_files,
            top_module="ibex_core",
            design_id="lowrisc_ibex_core_asap7",
            clock_period_ns=1.0,
            clock_port="clk_i",
            include_dirs=ib_incs,
            use_slang="auto",
            work_dir=Path("/content/tmp_v3_ibex_sv2v_eda"),
            timeout_sec=180,
        )
        ib_or_s = time.perf_counter() - t1
        ibex_res = {
            "status": "ok",
            "frontend_used": ib_rep.frontend_used,
            "files_used": len(ib_files),
            "pred_sec": round(ib_pred_s, 2),
            "openroad_sec": round(ib_or_s, 2),
            "speedup_x": round(ib_or_s / max(ib_pred_s, 0.01), 1),
            "unique_logic_modules": ib_rep.unique_logic_modules,
            "total_logic_instances": ib_rep.total_logic_instances,
            "pred_logic_area_um2": ib_rep.logic_area_um2,
            "true_openroad_area_um2": round(ib_lbl.area_um2, 2),
            "area_err_pct": round(abs(ib_rep.logic_area_um2 - ib_lbl.area_um2) / max(ib_lbl.area_um2, 1e-3) * 100.0, 1),
            "pred_worst_block_at_ns": ib_rep.worst_block_arrival_ns,
            "pred_core_at_ns": ib_rep.estimated_core_arrival_ns,
            "true_openroad_at_ns": round(ib_lbl.arrival_time_ns, 4),
            "at_err_pct": round(abs(ib_rep.estimated_core_arrival_ns - ib_lbl.arrival_time_ns) / max(ib_lbl.arrival_time_ns, 1e-3) * 100.0, 1),
            "pred_power_mw": ib_rep.total_power_mw,
            "true_openroad_power_mw": round(ib_lbl.total_power_mw, 5),
            "power_err_pct": round(abs(ib_rep.total_power_mw - ib_lbl.total_power_mw) / max(ib_lbl.total_power_mw, 1e-5) * 100.0, 1),
            "critical_block": ib_rep.critical_block,
            "top_blocks": [
                {"module": b.module_name, "count": b.instance_count, "nodes": b.sog_nodes, "area": b.total_area_um2, "at_ns": b.pred_arrival_ns, "pwr_mw": b.total_power_mw}
                for b in ib_rep.logic_blocks[:8]
            ],
        }
        print(
            f"\n[lowRISC Ibex SV ({ib_rep.frontend_used})] Pred={ib_pred_s:.2f}s vs OpenROAD={ib_or_s:.2f}s ({ibex_res['speedup_x']}x faster) | "
            f"Area {ib_rep.logic_area_um2:.1f} vs {ib_lbl.area_um2:.1f} um2 ({ibex_res['area_err_pct']}%) | "
            f"AT {ib_rep.estimated_core_arrival_ns:.3f} vs {ib_lbl.arrival_time_ns:.3f} ns ({ibex_res['at_err_pct']}%) | "
            f"Pwr {ib_rep.total_power_mw:.3f} vs {ib_lbl.total_power_mw:.3f} mW ({ibex_res['power_err_pct']}%)",
            flush=True,
        )
    except Exception as exc:
        ibex_res = {"status": f"error: {str(exc)[:800]}"}
        print("Ibex error:", str(exc)[:600], flush=True)

    # -------------------------------------------------------------------------
    # 2. Parallel 8-Core Timing Check on 64-bit OpenHW CVA6 / Ariane136
    # -------------------------------------------------------------------------
    ar_dir = orfs_dir / "flow" / "designs" / "src" / "ariane136"
    ar_files = sorted(p for p in ar_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".sv", ".v"))
    t_ar = time.perf_counter()
    ar_rep = predict_hierarchical_ppa(
        rtl_files=ar_files,
        surrogate=surrogate_v3,
        top_module="ariane",
        pdk="asap7",
        clock_period_ns=0.75,
        max_nodes_per_block=25000,
        include_dirs=[ar_dir],
        use_slang="auto",
        work_dir=Path("/content/tmp_v3_ariane_fast"),
    )
    ar_sec = time.perf_counter() - t_ar
    ariane_res = {
        "status": "ok",
        "frontend_used": ar_rep.frontend_used,
        "pred_sec_parallel": round(ar_sec, 2),
        "speedup_vs_seq_943s": round(943.79 / max(ar_sec, 0.1), 1),
        "unique_logic_modules": ar_rep.unique_logic_modules,
        "total_logic_instances": ar_rep.total_logic_instances,
        "total_area_um2": ar_rep.total_area_um2,
        "logic_area_um2": ar_rep.logic_area_um2,
        "sram_area_um2": ar_rep.sram_area_um2,
        "total_sram_macros": ar_rep.total_sram_macros,
        "total_sram_kbits": ar_rep.total_sram_kbits,
        "total_power_mw": ar_rep.total_power_mw,
        "estimated_core_at_ns": ar_rep.estimated_core_arrival_ns,
        "estimated_fmax_ghz": ar_rep.estimated_fmax_ghz,
        "critical_block": ar_rep.critical_block,
    }
    print(
        f"[64-bit OpenHW Ariane136 Parallel] {ar_sec:.2f}s ({ariane_res['speedup_vs_seq_943s']}x faster than 943.8s!) | "
        f"Area={ar_rep.total_area_um2:.1f} um2 | SRAM={ar_rep.total_sram_macros} macros ({ar_rep.total_sram_kbits} Kb)",
        flush=True,
    )

    out = {"slang_mode": slang_mode, "sv2v_available": has_sv2v, "lowrisc_ibex_sv": ibex_res, "ariane136_parallel": ariane_res}
    (ckpt_dir / "v3_ibex_and_ariane_fast.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("V3_IBEX_ARIANE_JSON:\n" + json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
