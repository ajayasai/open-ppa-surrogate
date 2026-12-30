"""Cross-Node Transfer Learning Benchmark: CircuitNet 3.0 (45nm Planar) -> ASAP7 (7nm FinFET).

1. Sweeps 29 parameterized RTL blocks x 2 7nm clock targets (0.5 ns = 2 GHz, 1.0 ns = 1 GHz)
   through Yosys + OpenROAD 26Q4 + OpenSTA using ASAP7 RVT 7.5-track 7nm FinFET libraries
   (58 real 7nm PPA samples across 6 hardware families, cached to Google Drive).
2. Benchmarks zero-shot generalization on 12 unseen 7nm hardware blocks:
   - From-Scratch 6-Layer Endpoint BiGNN (38 ASAP7 blocks)
   - 45nm -> 7nm Cross-Node Fine-Tuned BiGNN (loaded from CircuitNet 3.0 45nm checkpoint!)
   - 45nm -> 7nm Fine-Tuned Stacked Ensemble (LightGBM + Fine-Tuned BiGNN)
3. Evaluates our 4 cycle-equivalent `dot_l8_w8_chain` microarchitectural rewrites at 7nm FinFET
   (clk = 0.5 ns / 2 GHz) to compare 45nm vs 7nm scaling and pre-synthesis surrogate ranking!
"""

from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from open_ppa.data import PPADatasetSample, generate_benchmark_suite, group_train_val_test_split
from open_ppa.data.dataset import TARGET_NAMES
from open_ppa.data.rtl_benchmarks import make_dot_product
from open_ppa.dse.demo_rewrites import DOT_L8_W8_REWRITES
from open_ppa.dse.explorer import EnsembleSurrogate
from open_ppa.eda import OpenROADOracle
from open_ppa.models import TabularPPASurrogate, evaluate_ppa_predictions
from open_ppa.models.gnn_surrogate import GNNPPASurrogate
from open_ppa.sog import extract_global_features, load_sog_json, rtl_to_sog_json


def _ordered_asap7_libs(asap7_dir: Path) -> list[Path]:
    """Ensure INVBUF (defining `time_unit : 1ps`) is loaded first, followed by SIMPLE/AO/OA/SEQ."""
    libs = sorted(p for p in asap7_dir.glob("*.lib") if not p.name.startswith("_openppa_"))
    priority = ("INVBUF", "SIMPLE", "AO", "OA", "SEQ")
    def _rank(p: Path) -> tuple[int, str]:
        up = p.name.upper()
        for i, key in enumerate(priority):
            if f"_{key}_" in up:
                return (i, p.name)
        return (len(priority), p.name)
    return sorted(libs, key=_rank)


def _run_asap7_job(args):
    spec, clk_ns, work_root, lib_files, lef_files = args
    design_dir = Path(work_root) / f"{spec.design_id}_clk{str(clk_ns).replace('.', 'p')}"
    design_dir.mkdir(parents=True, exist_ok=True)
    rtl_path = spec.write(design_dir)
    sog_json = design_dir / "sog.json"

    rtl_to_sog_json([rtl_path], sog_json, top_module=spec.top_module)
    sog = load_sog_json(sog_json, top_module=spec.top_module)
    g_feats = extract_global_features(sog, clock_period_ns=clk_ns)

    oracle = OpenROADOracle(
        liberty_files=lib_files,
        lef_files=lef_files,
        pdk_name="asap7",
        allow_abc_fallback=True,
    )
    label = oracle.evaluate(
        [rtl_path],
        top_module=spec.top_module,
        design_id=f"{spec.design_id}_asap7_clk{clk_ns}",
        clock_period_ns=clk_ns,
        work_dir=design_dir / "eda",
    )
    targets = np.array([label.area_um2, label.arrival_time_ns, label.total_power_mw], dtype=np.float32)
    sample = PPADatasetSample(
        design_id=label.design_id,
        source_group=spec.source_group,
        sog=sog,
        global_features=g_feats,
        targets=targets,
        clock_period_ns=clk_ns,
        wns_ns=label.wns_ns,
    )
    return sample, label.flow_stage


def _sanitize_asap7_liberties(libs: list[Path]) -> None:
    """Fix missing semicolons on `area : <num>` lines in upstream ASAP7 INVBUF_220122.lib
    and clear Yosys's SCL cache so ABC loads all 37 BUF/INV cells cleanly.
    """
    import re, shutil

    pat = re.compile(r"^(\s*area\s*:\s*[0-9eE.+\-]+)[ \t]*$", re.MULTILINE)
    changed = False
    for p in libs:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        fixed, n = pat.subn(r"\1;", txt)
        if n > 0:
            p.write_text(fixed, encoding="utf-8")
            print(f"Sanitized {n} missing area semicolons in {p.name}", flush=True)
            changed = True
    if changed:
        for cache_dir in Path("/tmp").glob("yosys-liberty-scl-cache-*"):
            shutil.rmtree(cache_dir, ignore_errors=True)


def main() -> None:
    drive_root = Path("/content/drive/MyDrive/OpenPPA_Workspace")
    ckpt_dir = drive_root / "checkpoints"
    asap7_dir = Path("/content/eda_tools/pdk/asap7")

    asap7_libs = _ordered_asap7_libs(asap7_dir)
    _sanitize_asap7_liberties(asap7_libs)
    # Pre-merge the 5 split ASAP7 libraries once before spawning parallel workers
    from open_ppa.eda.openroad_oracle import merge_liberty_files
    merged_lib = asap7_dir / "_openppa_merged_for_yosys.lib"
    merge_liberty_files(asap7_libs, merged_lib)
    print(f"Merged {len(asap7_libs)} ASAP7 Liberty files -> {merged_lib.name} ({merged_lib.stat().st_size / 1e6:.1f} MB)", flush=True)
    asap7_lefs = sorted(
        asap7_dir.glob("*.lef"),
        key=lambda p: (0 if "tech" in p.name.lower() else 1, p.name),
    )
    print(f"ASAP7 7nm FinFET | libs={len(asap7_libs)} | lefs={[p.name for p in asap7_lefs]}", flush=True)
    assert len(asap7_libs) >= 4, f"Missing ASAP7 .lib files in {asap7_dir}"
    assert len(asap7_lefs) >= 2, f"Missing ASAP7 .lef files in {asap7_dir}"

    # 1. Run or load 58-block ASAP7 7nm OpenROAD 26Q4 + OpenSTA sweep
    asap7_cache = drive_root / "sog_cache" / "dataset_asap7_7nm_openroad.pkl"
    flow_stages: dict[str, int] = {}
    asap7_samples: list[PPADatasetSample] = []

    if asap7_cache.exists():
        with asap7_cache.open("rb") as f:
            cached = pickle.load(f)
        if cached:
            asap7_samples = cached
            print(f"Loaded {len(asap7_samples)} cached ASAP7 7nm samples from Drive.", flush=True)

    if not asap7_samples:
        specs = generate_benchmark_suite(compact=True)
        clocks_ns = [0.5, 1.0]  # 2 GHz and 1 GHz realistic 7nm FinFET targets
        jobs = [(s, clk, "/content/tmp_asap7_sweep", asap7_libs, asap7_lefs) for s in specs for clk in clocks_ns]
        n_workers = max(1, os.cpu_count() or 2)
        print(f"Running {len(jobs)} ASAP7 7nm RTL->SOG + OpenROAD/OpenSTA jobs across {n_workers} workers...", flush=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_asap7_job, j) for j in jobs]
            for fut in as_completed(futs):
                try:
                    sample, stage = fut.result()
                    asap7_samples.append(sample)
                    flow_stages[stage] = flow_stages.get(stage, 0) + 1
                except Exception as exc:
                    print("Skipped ASAP7 job:", exc, flush=True)
        print(f"Completed {len(asap7_samples)}/{len(jobs)} ASAP7 7nm runs in {time.perf_counter()-t0:.1f}s | stages={flow_stages}", flush=True)
        if not asap7_samples:
            raise RuntimeError("0 ASAP7 samples collected!")
        with asap7_cache.open("wb") as f:
            pickle.dump(asap7_samples, f)

    # Sanity stats of 7nm silicon numbers (should be ~25-40x smaller area & ~4-6x faster than 45nm!)
    all_y = np.stack([s.targets for s in asap7_samples], axis=0)
    node_stats = {
        "area_um2_median": round(float(np.median(all_y[:, 0])), 2),
        "area_um2_max": round(float(np.max(all_y[:, 0])), 2),
        "arrival_ns_median": round(float(np.median(all_y[:, 1])), 4),
        "arrival_ns_max": round(float(np.max(all_y[:, 1])), 4),
        "power_mw_median": round(float(np.median(all_y[:, 2])), 5),
        "flow_stages": flow_stages,
    }
    print("ASAP7 7nm physical distribution:", json.dumps(node_stats), flush=True)

    # 2. Cross-Node Transfer Learning: CircuitNet 3.0 (45nm) -> ASAP7 (7nm FinFET)
    tr, va, te = group_train_val_test_split(asap7_samples, train_frac=0.70, val_frac=0.15, seed=42)
    y_te = np.stack([s.targets for s in te], axis=0)
    print(f"ASAP7 7nm unseen-family split -> train: {len(tr)}, val: {len(va)}, test: {len(te)}", flush=True)

    # A. Tabular LightGBM (56d physics-activity features)
    m_lgb = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(tr)
    p_lgb, _ = m_lgb.predict(te)

    # B. From-Scratch 6-Layer Endpoint BiGNN on 38 ASAP7 7nm blocks
    m_scratch = GNNPPASurrogate(hidden_dim=192, num_layers=6, dropout=0.12, seed=42)
    m_scratch.fit(tr, val_samples=va, epochs=90, batch_size=8, lr=8e-4, patience=20, verbose=False)
    p_scratch, _ = m_scratch.predict(te, mc_samples=10)

    # C. 45nm -> 7nm Cross-Node Fine-Tuned BiGNN (pre-trained on 1,976 CircuitNet 3.0 45nm designs!)
    foundation_ckpt = ckpt_dir / "ep_res_gnn_v2_s42.pt"
    assert foundation_ckpt.exists(), f"Missing 45nm foundation checkpoint: {foundation_ckpt}"
    m_ft = GNNPPASurrogate.load(foundation_ckpt)
    m_ft.fine_tune(
        tr,
        target_val_samples=va,
        epochs=90,
        batch_size=8,
        lr=4e-4,
        backbone_lr_mult=0.25,
        patience=22,
        checkpoint_path=ckpt_dir / "ft_asap7_7nm_gnn.pt",
        verbose=False,
    )
    p_ft, _ = m_ft.predict(te, mc_samples=10)

    # D. Cross-Node Fine-Tuned Stacked Ensemble (LightGBM + 45nm->7nm Fine-Tuned BiGNN)
    m_stack = EnsembleSurrogate([m_lgb, m_ft]).fit_weights(va)
    p_stack, _ = m_stack.predict(te)

    # 3. Evaluate the 4 cycle-equivalent `dot_l8_w8_chain` microarchitectural rewrites at 7nm FinFET!
    baseline_spec = make_dot_product(lanes=8, width=8, balanced_tree=False)
    rw_dir = Path("/content/tmp_asap7_rewrites")
    rw_dir.mkdir(exist_ok=True)
    oracle_7nm = OpenROADOracle(liberty_files=asap7_libs, lef_files=asap7_lefs, pdk_name="asap7")
    clk_7nm = 0.5  # 2 GHz target at 7nm FinFET
    rewrite_rows = []

    for name, vcode in [("baseline_chain", baseline_spec.verilog_code)] + list(DOT_L8_W8_REWRITES.items()):
        vdir = rw_dir / name
        vdir.mkdir(exist_ok=True)
        vpath = vdir / "dot_l8_w8_chain.v"
        vpath.write_text(vcode, encoding="utf-8")

        sog_json = vdir / "sog.json"
        rtl_to_sog_json([vpath], sog_json, top_module="dot_l8_w8_chain")
        sog = load_sog_json(sog_json, top_module="dot_l8_w8_chain")
        feats = extract_global_features(sog, clock_period_ns=clk_7nm)
        samp = PPADatasetSample(name, "dot_product_tree", sog, feats, np.zeros(3, dtype=np.float32), clock_period_ns=clk_7nm)
        pred, _ = m_stack.predict([samp])
        lbl = oracle_7nm.evaluate([vpath], top_module="dot_l8_w8_chain", design_id=name, clock_period_ns=clk_7nm, work_dir=vdir / "eda")
        rewrite_rows.append(
            {
                "variant": name,
                "sog_depth": int(np.max(sog.fwd_depth)),
                "pred_area_um2": round(float(pred[0, 0]), 2),
                "true_area_um2": round(lbl.area_um2, 2),
                "pred_at_ns": round(float(pred[0, 1]), 4),
                "true_at_ns": round(lbl.arrival_time_ns, 4),
                "true_fmax_ghz": round(1.0 / max(lbl.arrival_time_ns, 1e-4), 2),
                "pred_pwr_mw": round(float(pred[0, 2]), 5),
                "true_pwr_mw": round(lbl.total_power_mw, 5),
                "flow_stage": lbl.flow_stage,
            }
        )

    out = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pdk": "ASAP7 (7nm FinFET RVT 7.5t)",
        "n_samples": len(asap7_samples),
        "physical_stats": node_stats,
        "split": {"train": len(tr), "val": len(va), "test": len(te)},
        "stack_weights_LGB_FTGNN": np.round(m_stack.weights, 4).tolist(),
        "transfer_metrics": {
            "LightGBM_ASAP7_56d": evaluate_ppa_predictions(y_te, p_lgb, target_names=TARGET_NAMES, top_k=5),
            "FromScratch_BiGNN_ASAP7": evaluate_ppa_predictions(y_te, p_scratch, target_names=TARGET_NAMES, top_k=5),
            "CrossNode_45nm_to_7nm_FT_BiGNN": evaluate_ppa_predictions(y_te, p_ft, target_names=TARGET_NAMES, top_k=5),
            "CrossNode_45nm_to_7nm_FT_Stacked": evaluate_ppa_predictions(y_te, p_stack, target_names=TARGET_NAMES, top_k=5),
        },
        "asap7_7nm_rewrite_benchmark": rewrite_rows,
    }
    (ckpt_dir / "asap7_7nm_cross_node_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("ASAP7_7NM_RESULTS_JSON:\n" + json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
