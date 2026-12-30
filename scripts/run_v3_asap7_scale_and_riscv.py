"""OpenPPA v3 Ultra-Scale Benchmark:
1. Verifies native built-in Yosys `read_slang` IEEE 1800-2017 SystemVerilog support (Yosys 0.67+).
2. Scales our 7nm FinFET (`ASAP7`) ground-truth dataset from 58 synthetic blocks -> 250+ REAL open-source
   silicon designs from `CircuitNet 3.0` synthesized & timed live via 8-core OpenROAD 26Q4 + OpenSTA.
3. Trains the **v3 7nm FinFET Foundation Surrogate** (3-seed Cross-Node Fine-Tuned Endpoint BiGNN +
   LightGBM + XGBoost stacked ensemble) with leak-free family splits and compares v2 vs v3 head-to-head.
4. Benchmarks **FOUR** multi-module RISC-V SystemVerilog/Verilog cores at 7nm FinFET with native `read_slang`:
   - `KMHv3_CoreSlice.sv` (Kunminghu-v3 OoO + YunSuan Vector + 320 Kb `SRAMTemplate_*`, validated vs OpenROAD)
   - Real upstream `lowRISC Ibex` (`ibex_core` from ORFS `ibex_sv`, native `read_slang`, validated vs OpenROAD)
   - Real upstream `ORFS riscv32i` (`riscv_top` + `riscv` core + `4x fakeram7_256x32`, validated vs OpenROAD)
   - Real upstream 64-bit `OpenHW CVA6 / Ariane136` (`ariane` with 136 SRAM macros, hierarchical 7nm roll-up)
"""

from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", category=UserWarning)

from open_ppa.data import PPADatasetSample, group_train_val_test_split
from open_ppa.data.circuitnet_loader import discover_circuitnet_samples
from open_ppa.data.dataset import TARGET_NAMES
from open_ppa.dse.explorer import EnsembleSurrogate
from open_ppa.eda import OpenROADOracle
from open_ppa.eda.openroad_oracle import merge_liberty_files
from open_ppa.models import TabularPPASurrogate, evaluate_ppa_predictions
from open_ppa.models.gnn_surrogate import GNNPPASurrogate
from open_ppa.sog import (
    extract_global_features,
    predict_hierarchical_ppa,
    yosys_slang_available,
)
from open_ppa.sog.yosys_runner import _resolve_slang_plugin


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


def _detect_top_module_from_rtl(rtl_path: Path, design_id: str) -> str:
    """Infer the Verilog top module from a CircuitNet 3.0 single-file RTL source."""
    txt = rtl_path.read_text(encoding="utf-8", errors="ignore")
    # Strip single-line and block comments before regex search
    txt_nc = re.sub(r"//.*?$|/\*.*?\*/", "", txt, flags=re.MULTILINE | re.DOTALL)
    mods = re.findall(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_]*)\s*[#(;]", txt_nc)
    if not mods:
        # Fallback from filename `<id>.<name>.<clk>.v`
        parts = rtl_path.stem.split(".")
        return parts[1] if len(parts) >= 2 else design_id
    if len(mods) == 1:
        return mods[0]
    # Prefer module name matching design_id suffix, otherwise last module (most Verilog files define leaves first)
    clean_id = re.sub(r"^[0-9]+[_\.]", "", re.sub(r"\.e[0-9]+$", "", design_id))
    for m in mods:
        if m.lower() == clean_id.lower():
            return m
    # Prefer a module that is never instantiated by other modules in the file
    instantiated = set()
    for m in mods:
        if re.search(rf"\b{re.escape(m)}\s+(?:#\s*\([^)]*\)\s*)?[A-Za-z_]\w*\s*\(", txt_nc):
            instantiated.add(m)
    roots = [m for m in mods if m not in instantiated]
    return roots[0] if roots else mods[-1]


def _eval_cn_design_asap7(args):
    """Worker: synthesize a real CircuitNet 3.0 RTL file to ASAP7 7nm via OpenROAD 26Q4 + OpenSTA."""
    design_id, source_group, rtl_path_str, clock_port, sog, work_root, lib_files, lef_files = args
    rtl_path = Path(rtl_path_str)
    top_mod = _detect_top_module_from_rtl(rtl_path, design_id)
    run_dir = Path(work_root) / re.sub(r"[^A-Za-z0-9_.-]+", "_", design_id)[:80]

    oracle = OpenROADOracle(
        liberty_files=lib_files,
        lef_files=lef_files,
        pdk_name="asap7",
        allow_abc_fallback=False,
    )
    clk_ns = 1.0
    lbl = oracle.evaluate(
        [rtl_path],
        top_module=top_mod,
        design_id=f"cn7_{design_id}",
        clock_period_ns=clk_ns,
        clock_port=clock_port or "clk",
        work_dir=run_dir,
        timeout_sec=35,
    )
    if lbl.flow_stage != "openroad_post_synth":
        raise RuntimeError(f"Non-OpenROAD stage: {lbl.flow_stage}")
    if lbl.area_um2 <= 0.5 or lbl.arrival_time_ns <= 0.005 or lbl.total_power_mw <= 1e-6:
        raise RuntimeError(
            f"Degenerate label for {design_id}: area={lbl.area_um2}, at={lbl.arrival_time_ns}, pwr={lbl.total_power_mw}"
        )
    # Re-extract 56d global features at exact 1.0 ns ASAP7 target clock period
    g_feats = extract_global_features(sog, clock_period_ns=clk_ns)
    targets = np.array([lbl.area_um2, lbl.arrival_time_ns, lbl.total_power_mw], dtype=np.float32)
    return PPADatasetSample(
        design_id=f"cn7_{design_id}",
        source_group=source_group,
        sog=sog,
        global_features=g_feats,
        targets=targets,
        clock_period_ns=clk_ns,
        wns_ns=lbl.wns_ns,
    )


def _ensure_orfs_sparse(orfs_dir: Path) -> Path:
    """Fast sparse checkout (~4s) of real open-source RISC-V cores from OpenROAD-flow-scripts."""
    if not (orfs_dir / ".git").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git",
                str(orfs_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    subprocess.run(
        [
            "git",
            "-C",
            str(orfs_dir),
            "sparse-checkout",
            "set",
            "flow/designs/src/ibex_sv",
            "flow/designs/src/ibex",
            "flow/designs/asap7/ibex",
            "flow/designs/src/riscv32i",
            "flow/designs/src/ariane136",
            "flow/designs/nangate45/ariane136",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return orfs_dir


def _collect_design_files(src_dir: Path, config_mk: Path | None = None) -> tuple[list[Path], list[Path]]:
    """Collect RTL source files & include dirs for an ORFS design cleanly."""
    inc_dirs: list[Path] = []
    if src_dir.exists():
        inc_dirs.append(src_dir)
        for d in sorted(src_dir.rglob("*")):
            if d.is_dir() and any(d.glob("*.svh")) or (d.is_dir() and any(d.glob("*.vh"))):
                inc_dirs.append(d)

    # Check if config.mk explicitly lists filenames or order
    files: list[Path] = []
    if src_dir.exists():
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            low = p.name.lower()
            if p.suffix.lower() not in (".v", ".sv"):
                continue
            if any(skip in low for skip in ("_tb", "testbench", "_sim", "verilator", "xilinx", "fpga", "lint", "tracer")):
                continue
            files.append(p)
    return files, sorted(set(inc_dirs))


def _evaluate_model_metrics(model, samples: list[PPADatasetSample]) -> dict:
    y_true = np.stack([s.targets for s in samples], axis=0)
    mu, _ = model.predict(samples)
    m5 = evaluate_ppa_predictions(y_true, mu, TARGET_NAMES, top_k=5)
    m10 = evaluate_ppa_predictions(y_true, mu, TARGET_NAMES, top_k=10)
    return {
        k: {
            "r2": v["r2"],
            "mae": v["mae"],
            "mape_pct": v["mape_pct"],
            "spearman_rho": v["spearman_rho"],
            "top5_recall": v["top5_recall"],
            "top10_recall": m10[k]["top10_recall"],
        }
        for k, v in m5.items()
    }


def main() -> None:
    drive_root = Path("/content/drive/MyDrive/OpenPPA_Workspace")
    ckpt_dir = drive_root / "checkpoints"
    cache_dir = drive_root / "sog_cache"
    asap7_dir = Path("/content/eda_tools/pdk/asap7")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    n_cpus = max(1, os.cpu_count() or 2)
    slang_mode = _resolve_slang_plugin("yosys")
    print(
        f"=== OpenPPA v3 Ultra-Scale 7nm Foundation & Real RISC-V Benchmark ===\n"
        f"GPU={gpu_name} | CPUs={n_cpus} | read_slang={slang_mode} (available={yosys_slang_available()})",
        flush=True,
    )

    asap7_libs = _ordered_asap7_libs(asap7_dir)
    asap7_lefs = sorted(asap7_dir.glob("*.lef"), key=lambda p: (0 if "tech" in p.name.lower() else 1, p.name))
    merged_lib = asap7_dir / "_openppa_merged_for_yosys.lib"
    if not merged_lib.exists():
        merge_liberty_files(asap7_libs, merged_lib)

    # =========================================================================
    # PHASE 1: Build/Load 250+ Real Silicon 7nm FinFET (ASAP7) OpenROAD Dataset
    # =========================================================================
    v3_cache = cache_dir / "dataset_asap7_v3_real.pkl"
    with (cache_dir / "dataset_asap7_7nm_openroad.pkl").open("rb") as f:
        synth_asap7_58 = pickle.load(f)

    if v3_cache.exists():
        with v3_cache.open("rb") as f:
            asap7_v3_samples = pickle.load(f)
        print(f"Loaded {len(asap7_v3_samples)} cached v3 7nm real-silicon samples from Drive.", flush=True)
    else:
        # Load cached 1,976 CircuitNet 3.0 SOG graphs + ensure raw Verilog files are present
        with (cache_dir / "dataset_circuitnet3_v2_27_56d.pkl").open("rb") as f:
            cn_sog_samples = pickle.load(f)
        sog_by_id = {s.design_id: s for s in cn_sog_samples}

        cn_root = Path("/content/circuitnet3_raw")
        cn_root.mkdir(exist_ok=True)
        if not any(cn_root.rglob("*.v")):
            from huggingface_hub import hf_hub_download

            print("Extracting SKLP-EDA-LAB/CircuitNet3.0 RTL corpus to local SSD...", flush=True)
            zip_path = hf_hub_download(repo_id="SKLP-EDA-LAB/CircuitNet3.0", filename="circuitNetv3.zip", repo_type="dataset")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(cn_root)

        cn_meta = discover_circuitnet_samples(cn_root, max_samples=None, include_augmented=True, deduplicate_rtl=True)
        # Pick 1 diverse representative per hardware family (`source_group`), size 80..6000 SOG nodes
        # so synthesis is fast (~1-6s/design) yet spans wide real-world hardware diversity!
        seen_groups: set[str] = set()
        candidates = []
        for meta in cn_meta:
            if meta.source_group in seen_groups:
                continue
            s_obj = sog_by_id.get(meta.design_id)
            if s_obj is None or not meta.rtl_path.exists():
                continue
            n_nodes = s_obj.sog.num_nodes
            if 80 <= n_nodes <= 6500 and meta.rtl_path.stat().st_size <= 60_000:
                seen_groups.add(meta.source_group)
                candidates.append((meta, s_obj))

        # Sort deterministically by (node_count % 7, design_id) to get balanced small/medium/large mix
        rng = np.random.default_rng(42)
        order = rng.permutation(len(candidates))
        target_real_jobs = min(240, len(candidates))
        selected = [candidates[i] for i in order[:target_real_jobs]]
        print(
            f"Synthesizing {len(selected)} unique real CircuitNet 3.0 RTL families on ASAP7 7nm "
            f"(OpenROAD 26Q4 + OpenSTA) across {n_cpus} CPU cores...",
            flush=True,
        )

        work_7nm = Path("/content/tmp_asap7_v3_real")
        work_7nm.mkdir(exist_ok=True)
        jobs = [
            (
                meta.design_id,
                meta.source_group,
                str(meta.rtl_path),
                meta.clock_port,
                s_obj.sog,
                str(work_7nm),
                asap7_libs,
                asap7_lefs,
            )
            for meta, s_obj in selected
        ]

        t0 = time.perf_counter()
        real_7nm: list[PPADatasetSample] = []
        failed = 0
        with ProcessPoolExecutor(max_workers=n_cpus) as ex:
            futs = [ex.submit(_eval_cn_design_asap7, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                try:
                    real_7nm.append(fut.result())
                except Exception:
                    failed += 1
                if idx % 40 == 0 or idx == len(jobs):
                    print(
                        f"  Progress: {idx}/{len(jobs)} finished | ok={len(real_7nm)} | skipped={failed} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        asap7_v3_samples = list(synth_asap7_58) + real_7nm
        with v3_cache.open("wb") as f:
            pickle.dump(asap7_v3_samples, f)
        print(
            f"Saved {len(asap7_v3_samples)} total ASAP7 7nm OpenROAD samples "
            f"(58 parameterized + {len(real_7nm)} real CircuitNet silicon families) in {time.perf_counter()-t0:.1f}s!",
            flush=True,
        )

    n_families = len({s.source_group for s in asap7_v3_samples})
    tr_v3, va_v3, te_v3 = group_train_val_test_split(asap7_v3_samples, train_frac=0.72, val_frac=0.14, seed=42)
    print(
        f"\n[Phase 2] ASAP7 v3 Dataset: {len(asap7_v3_samples)} designs across {n_families} unique families "
        f"-> train={len(tr_v3)}, val={len(va_v3)}, unseen_test={len(te_v3)}",
        flush=True,
    )

    # Load v2 baseline (trained ONLY on 38 synthetic ASAP7 blocks) for honest apples-to-apples comparison
    tr_v2, va_v2, _ = group_train_val_test_split(synth_asap7_58, train_frac=0.70, val_frac=0.15, seed=42)
    m_lgb_v2 = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(tr_v2)
    m_ft_v2 = GNNPPASurrogate.load(ckpt_dir / "ft_asap7_7nm_gnn.pt")
    surrogate_v2 = EnsembleSurrogate([m_lgb_v2, m_ft_v2]).fit_weights(va_v2)

    # Train v3 Tabular models (LightGBM + XGBoost) on 56d physics features
    t_tr = time.perf_counter()
    m_lgb_v3 = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(tr_v3)
    m_xgb_v3 = TabularPPASurrogate(backend="xgboost", n_ensemble=5, seed=42).fit(tr_v3)
    m_lgb_v3.save(ckpt_dir / "asap7_v3_lgb.pkl")
    m_xgb_v3.save(ckpt_dir / "asap7_v3_xgb.pkl")
    print(f"Trained v3 LightGBM + XGBoost (56d) in {time.perf_counter()-t_tr:.1f}s", flush=True)

    # Load or train v3 3-Seed Cross-Node Fine-Tuned Endpoint BiGNN (45nm CircuitNet 3.0 -> 7nm Real Silicon!)
    v3_gnns = []
    for seed in (42, 137, 2026):
        t_s = time.perf_counter()
        ft_ckpt = ckpt_dir / f"asap7_v3_gnn_s{seed}.pt"
        if ft_ckpt.exists():
            m_gnn = GNNPPASurrogate.load(ft_ckpt)
            print(f"  Loaded cached v3 45nm->7nm Fine-Tuned BiGNN seed={seed} from {ft_ckpt.name}", flush=True)
        else:
            base_ckpt = ckpt_dir / f"ep_res_gnn_v2_s{seed}.pt"
            if not base_ckpt.exists():
                base_ckpt = ckpt_dir / "ep_res_gnn_v2_s42.pt"
            m_gnn = GNNPPASurrogate.load(base_ckpt)
            hist = m_gnn.fine_tune(
                tr_v3,
                target_val_samples=va_v3,
                epochs=90,
                batch_size=12,
                lr=3.5e-4,
                backbone_lr_mult=0.25,
                patience=18,
                checkpoint_path=ft_ckpt,
                verbose=False,
            )
            print(
                f"  v3 45nm->7nm Fine-Tuned BiGNN seed={seed}: best_val={hist.best_val_loss:.4f} "
                f"@ ep {hist.best_epoch} ({time.perf_counter()-t_s:.1f}s)",
                flush=True,
            )
        v3_gnns.append(m_gnn)

    gnn3_v3 = EnsembleSurrogate(v3_gnns).fit_weights(va_v3)
    surrogate_v3 = EnsembleSurrogate([m_lgb_v3, m_xgb_v3, *v3_gnns]).fit_weights(va_v3)

    v3_eval = {
        "dataset_total": len(asap7_v3_samples),
        "unique_families": n_families,
        "split": {"train": len(tr_v3), "val": len(va_v3), "test": len(te_v3)},
        "v2_38synth_on_v3_test": _evaluate_model_metrics(surrogate_v2, te_v3),
        "v3_lightgbm": _evaluate_model_metrics(m_lgb_v3, te_v3),
        "v3_xgboost": _evaluate_model_metrics(m_xgb_v3, te_v3),
        "v3_3seed_ft_bignn": _evaluate_model_metrics(gnn3_v3, te_v3),
        "v3_stacked_ensemble": _evaluate_model_metrics(surrogate_v3, te_v3),
    }
    print("\n=== v2 vs v3 Unseen 7nm Real-Silicon Test Metrics ===", flush=True)
    for mname in ("v2_38synth_on_v3_test", "v3_lightgbm", "v3_xgboost", "v3_3seed_ft_bignn", "v3_stacked_ensemble"):
        row = v3_eval[mname]
        print(
            f"  {mname:24s} | Area R2={row['area_um2']['r2']:+.4f} MAPE={row['area_um2']['mape_pct']:5.1f}% rho={row['area_um2']['spearman_rho']:.3f} | "
            f"AT R2={row['arrival_time_ns']['r2']:+.4f} MAPE={row['arrival_time_ns']['mape_pct']:5.1f}% rho={row['arrival_time_ns']['spearman_rho']:.3f} | "
            f"Pwr R2={row['total_power_mw']['r2']:+.4f} MAPE={row['total_power_mw']['mape_pct']:5.1f}% rho={row['total_power_mw']['spearman_rho']:.3f}",
            flush=True,
        )

    # =========================================================================
    # PHASE 3: Native `read_slang` Benchmarks on 4 Multi-Module RISC-V Cores
    # =========================================================================
    oracle_7nm = OpenROADOracle(liberty_files=asap7_libs, lef_files=asap7_lefs, pdk_name="asap7", allow_abc_fallback=False)
    orfs_dir = _ensure_orfs_sparse(Path("/content/orfs_sparse"))
    core_results: dict[str, dict] = {}

    # --- CORE 1: KMHv3_CoreSlice.sv (Kunminghu-v3 OoO + Vector + 320 Kb SRAM, now with native `read_slang`!) ---
    from run_kunminghu_benchmark import KMHV3_SLICE_SV

    work_kmh = Path("/content/tmp_v3_kmhv3")
    work_kmh.mkdir(exist_ok=True)
    kmh_sv = work_kmh / "KMHv3_CoreSlice.sv"
    kmh_sv.write_text(KMHV3_SLICE_SV, encoding="utf-8")

    t0 = time.perf_counter()
    kmh_rep = predict_hierarchical_ppa(
        rtl_files=[kmh_sv],
        surrogate=surrogate_v3,
        top_module="KMHv3_CoreSlice",
        pdk="asap7",
        clock_period_ns=0.5,
        use_slang="auto",
        work_dir=work_kmh / "hier",
    )
    kmh_pred_s = time.perf_counter() - t0

    # Ground-truth OpenROAD validation on all 6 unique Kunminghu-v3 logic blocks
    true_la, true_lp, true_wat = 0.0, 0.0, 0.0
    kmh_blocks = []
    t_or = time.perf_counter()
    for blk in kmh_rep.logic_blocks:
        lbl = oracle_7nm.evaluate(
            [kmh_sv],
            top_module=blk.module_name,
            design_id=f"v3_kmh_{blk.module_name}",
            clock_period_ns=0.5,
            work_dir=work_kmh / f"eda_{blk.module_name}",
        )
        true_la += lbl.area_um2 * blk.instance_count
        true_lp += lbl.total_power_mw * blk.instance_count
        true_wat = max(true_wat, lbl.arrival_time_ns)
        kmh_blocks.append(
            {
                "module": blk.module_name,
                "count": blk.instance_count,
                "pred_area": blk.per_inst_area_um2,
                "true_area": round(lbl.area_um2, 2),
                "area_err_pct": round(abs(blk.per_inst_area_um2 - lbl.area_um2) / max(lbl.area_um2, 1e-3) * 100.0, 1),
                "pred_at_ns": blk.pred_arrival_ns,
                "true_at_ns": round(lbl.arrival_time_ns, 4),
                "at_err_pct": round(abs(blk.pred_arrival_ns - lbl.arrival_time_ns) / max(lbl.arrival_time_ns, 1e-3) * 100.0, 1),
                "pred_pwr_mw": blk.per_inst_power_mw,
                "true_pwr_mw": round(lbl.total_power_mw, 5),
            }
        )
    core_results["kmhv3_core_slice_v3"] = {
        "frontend_used": kmh_rep.frontend_used,
        "pred_sec": round(kmh_pred_s, 2),
        "openroad_sec": round(time.perf_counter() - t_or, 2),
        "pred_logic_area_um2": kmh_rep.logic_area_um2,
        "true_logic_area_um2": round(true_la, 2),
        "logic_area_err_pct": round(abs(kmh_rep.logic_area_um2 - true_la) / max(true_la, 1e-3) * 100.0, 1),
        "pred_logic_power_mw": kmh_rep.logic_power_mw,
        "true_logic_power_mw": round(true_lp, 5),
        "logic_power_err_pct": round(abs(kmh_rep.logic_power_mw - true_lp) / max(true_lp, 1e-5) * 100.0, 1),
        "pred_worst_at_ns": kmh_rep.worst_block_arrival_ns,
        "true_worst_at_ns": round(true_wat, 4),
        "worst_at_err_pct": round(abs(kmh_rep.worst_block_arrival_ns - true_wat) / max(true_wat, 1e-3) * 100.0, 1),
        "critical_block": kmh_rep.critical_block,
        "sram_area_um2": kmh_rep.sram_area_um2,
        "sram_kbits": kmh_rep.total_sram_kbits,
        "blocks": kmh_blocks,
    }
    print(
        f"\n[Core 1: KMHv3_CoreSlice (v3, {kmh_rep.frontend_used})] Area err={core_results['kmhv3_core_slice_v3']['logic_area_err_pct']}% | "
        f"Power err={core_results['kmhv3_core_slice_v3']['logic_power_err_pct']}% | "
        f"Crit AT err={core_results['kmhv3_core_slice_v3']['worst_at_err_pct']}% ({kmh_rep.critical_block})",
        flush=True,
    )

    # --- CORE 2: Real Upstream lowRISC Ibex SystemVerilog CPU (`ibex_sv` / `ibex`) ---
    ibex_src = orfs_dir / "flow" / "designs" / "src" / "ibex_sv"
    if not ibex_src.exists() or not any(ibex_src.rglob("*.sv")):
        ibex_src = orfs_dir / "flow" / "designs" / "src" / "ibex"
    ib_files, ib_incs = _collect_design_files(ibex_src)
    # Exclude wrapper top if ibex_core is present so ibex_core is clean
    ib_files = [p for p in ib_files if p.name not in ("ibex_top.sv", "ibex_top_tracing.sv")]
    print(f"\n[Core 2: lowRISC Ibex] src={ibex_src.name} | files={len(ib_files)} | incs={len(ib_incs)}", flush=True)
    try:
        t_ib = time.perf_counter()
        ib_rep = predict_hierarchical_ppa(
            rtl_files=ib_files,
            surrogate=surrogate_v3,
            top_module="ibex_core",
            pdk="asap7",
            clock_period_ns=1.0,
            max_nodes_per_block=25000,
            include_dirs=ib_incs,
            use_slang="auto",
            work_dir=Path("/content/tmp_v3_ibex_hier"),
        )
        ib_pred_s = time.perf_counter() - t_ib

        t_ib_or = time.perf_counter()
        ib_lbl = oracle_7nm.evaluate(
            ib_files,
            top_module="ibex_core",
            design_id="v3_ibex_core_asap7",
            clock_period_ns=1.0,
            clock_port="clk_i",
            include_dirs=ib_incs,
            use_slang="auto",
            work_dir=Path("/content/tmp_v3_ibex_eda"),
            timeout_sec=180,
        )
        ib_or_s = time.perf_counter() - t_ib_or
        core_results["lowrisc_ibex_sv"] = {
            "status": "ok",
            "frontend_used": ib_rep.frontend_used,
            "files_used": len(ib_files),
            "pred_sec": round(ib_pred_s, 2),
            "openroad_sec": round(ib_or_s, 2),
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
                {"module": b.module_name, "count": b.instance_count, "nodes": b.sog_nodes, "area": b.total_area_um2, "at_ns": b.pred_arrival_ns}
                for b in ib_rep.logic_blocks[:8]
            ],
        }
        print(
            f"  [Ibex {ib_rep.frontend_used}] Pred={ib_pred_s:.2f}s vs OpenROAD={ib_or_s:.2f}s | "
            f"Area {ib_rep.logic_area_um2:.1f} vs {ib_lbl.area_um2:.1f} um2 ({core_results['lowrisc_ibex_sv']['area_err_pct']}%) | "
            f"AT {ib_rep.estimated_core_arrival_ns:.3f} vs {ib_lbl.arrival_time_ns:.3f} ns ({core_results['lowrisc_ibex_sv']['at_err_pct']}%) | "
            f"Pwr {ib_rep.total_power_mw:.3f} vs {ib_lbl.total_power_mw:.3f} mW ({core_results['lowrisc_ibex_sv']['power_err_pct']}%)",
            flush=True,
        )
    except Exception as exc:
        core_results["lowrisc_ibex_sv"] = {"status": f"error: {str(exc)[:500]}", "files_used": len(ib_files)}
        print(f"  [Ibex error]: {str(exc)[:300]}", flush=True)

    # --- CORE 3: Real Upstream ORFS riscv32i (`riscv` core) v3 comparison ---
    rv_files, rv_incs = _collect_design_files(orfs_dir / "flow" / "designs" / "src" / "riscv32i")
    try:
        t_rv = time.perf_counter()
        rv_rep = predict_hierarchical_ppa(
            rtl_files=rv_files,
            surrogate=surrogate_v3,
            top_module="riscv",
            pdk="asap7",
            clock_period_ns=1.0,
            include_dirs=rv_incs,
            use_slang="auto",
            work_dir=Path("/content/tmp_v3_riscv_hier"),
        )
        rv_pred_s = time.perf_counter() - t_rv
        t_rv_or = time.perf_counter()
        rv_lbl = oracle_7nm.evaluate(
            rv_files,
            top_module="riscv",
            design_id="v3_riscv32i_asap7",
            clock_period_ns=1.0,
            clock_port="clk",
            work_dir=Path("/content/tmp_v3_riscv_eda"),
        )
        core_results["orfs_riscv32i_v3"] = {
            "status": "ok",
            "frontend_used": rv_rep.frontend_used,
            "pred_sec": round(rv_pred_s, 2),
            "openroad_sec": round(time.perf_counter() - t_rv_or, 2),
            "pred_logic_area_um2": rv_rep.logic_area_um2,
            "true_openroad_area_um2": round(rv_lbl.area_um2, 2),
            "area_err_pct": round(abs(rv_rep.logic_area_um2 - rv_lbl.area_um2) / max(rv_lbl.area_um2, 1e-3) * 100.0, 1),
            "pred_power_mw": rv_rep.total_power_mw,
            "true_openroad_power_mw": round(rv_lbl.total_power_mw, 5),
            "power_err_pct": round(abs(rv_rep.total_power_mw - rv_lbl.total_power_mw) / max(rv_lbl.total_power_mw, 1e-5) * 100.0, 1),
            "pred_core_at_ns": rv_rep.estimated_core_arrival_ns,
            "true_openroad_at_ns": round(rv_lbl.arrival_time_ns, 4),
            "critical_block": rv_rep.critical_block,
        }
        print(
            f"  [ORFS riscv32i v3] Area {rv_rep.logic_area_um2:.1f} vs {rv_lbl.area_um2:.1f} um2 "
            f"({core_results['orfs_riscv32i_v3']['area_err_pct']}%) | "
            f"Pwr {rv_rep.total_power_mw:.3f} vs {rv_lbl.total_power_mw:.3f} mW "
            f"({core_results['orfs_riscv32i_v3']['power_err_pct']}%)",
            flush=True,
        )
    except Exception as exc:
        core_results["orfs_riscv32i_v3"] = {"status": f"error: {str(exc)[:400]}"}

    # --- CORE 4: Real 64-bit OpenHW CVA6 / Ariane136 (`ariane` with 136 SRAM macros!) ---
    ar_src = orfs_dir / "flow" / "designs" / "src" / "ariane136"
    ar_files, ar_incs = _collect_design_files(ar_src)
    print(f"\n[Core 4: 64-bit OpenHW CVA6 / Ariane136] files={len(ar_files)} | incs={len(ar_incs)}", flush=True)
    if ar_files:
        try:
            t_ar = time.perf_counter()
            ar_rep = predict_hierarchical_ppa(
                rtl_files=ar_files,
                surrogate=surrogate_v3,
                top_module="ariane",
                pdk="asap7",
                clock_period_ns=0.75,
                max_nodes_per_block=25000,
                include_dirs=ar_incs,
                use_slang="auto",
                work_dir=Path("/content/tmp_v3_ariane_hier"),
            )
            ar_sec = time.perf_counter() - t_ar
            core_results["openhw_cva6_ariane136_64bit"] = {
                "status": "ok",
                "frontend_used": ar_rep.frontend_used,
                "files_used": len(ar_files),
                "pred_sec": round(ar_sec, 2),
                "unique_logic_modules": ar_rep.unique_logic_modules,
                "total_logic_instances": ar_rep.total_logic_instances,
                "total_area_um2": ar_rep.total_area_um2,
                "logic_area_um2": ar_rep.logic_area_um2,
                "sram_area_um2": ar_rep.sram_area_um2,
                "total_sram_macros": ar_rep.total_sram_macros,
                "total_sram_kbits": ar_rep.total_sram_kbits,
                "total_power_mw": ar_rep.total_power_mw,
                "logic_power_mw": ar_rep.logic_power_mw,
                "sram_power_mw": ar_rep.sram_power_mw,
                "worst_block_at_ns": ar_rep.worst_block_arrival_ns,
                "estimated_core_at_ns": ar_rep.estimated_core_arrival_ns,
                "estimated_fmax_ghz": ar_rep.estimated_fmax_ghz,
                "critical_block": ar_rep.critical_block,
                "top_hotspots": [
                    {"module": b.module_name, "count": b.instance_count, "nodes": b.sog_nodes, "area": b.total_area_um2, "at_ns": b.pred_arrival_ns, "pwr_mw": b.total_power_mw}
                    for b in ar_rep.logic_blocks[:10]
                ],
            }
            print(
                f"  [64-bit Ariane136 ({ar_rep.frontend_used})] Predicted full 64-bit Linux RISC-V core in {ar_sec:.2f}s! | "
                f"Area={ar_rep.total_area_um2:.0f} um2 (Logic={ar_rep.logic_area_um2:.0f}, SRAM={ar_rep.sram_area_um2:.0f} "
                f"[{ar_rep.total_sram_macros} macros, {ar_rep.total_sram_kbits} Kb]) | "
                f"Est Fmax={ar_rep.estimated_fmax_ghz:.2f} GHz (crit={ar_rep.critical_block}) | Power={ar_rep.total_power_mw:.2f} mW",
                flush=True,
            )
        except Exception as exc:
            core_results["openhw_cva6_ariane136_64bit"] = {"status": f"error: {str(exc)[:500]}", "files_used": len(ar_files)}
            print(f"  [Ariane136 error]: {str(exc)[:300]}", flush=True)

    final_payload = {
        "environment": {"gpu": gpu_name, "cpus": n_cpus, "slang_mode": slang_mode},
        "asap7_v3_foundation_eval": v3_eval,
        "real_riscv_cores_7nm": core_results,
    }
    out_json = ckpt_dir / "v3_asap7_foundation_and_riscv_results.json"
    out_json.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print("V3_BENCHMARK_JSON:\n" + json.dumps(final_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
