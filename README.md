# OpenPPA Surrogate — Open-Source RTL-Stage PPA Intelligence & Early DSE Platform

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ajayasai/open-ppa-surrogate/blob/main/notebooks/OpenPPA_Colab_Ultra.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source replication of **RTL-stage Power, Performance, and Area (PPA) intelligence** — inspired by **MasterRTL**, **RTL-Timer**, **CircuitNet 3.0**, and **RTLRewriter** — engineered to run end-to-end on **Google Colab** (zero Docker required) using **Yosys**, **OpenROAD / OpenSTA**, **Icarus Verilog**, **PyTorch**, **LightGBM/XGBoost**, and **Gemini**.

---

## Architecture: Two-Tier Early-PPA Funnel (v2)

```text
RTL Source (.v / .sv) or Multi-Module RISC-V SoC (e.g., Kunminghu-v3 `XSCore`) + Target Clock Period
   │
   ▼
[0. Large-Core Hierarchical & SRAM Frontend]          (`yosys_runner.py`, `sram_macros.py`, `hierarchy_runner.py`)
   │  • `yosys-slang` (`read_slang`) IEEE 1800-2017 SystemVerilog with automatic `read_verilog -sv` fallback
   │  • Auto-detects & blackboxes SRAM macros (`SRAMTemplate_*`, `fakeram*`, etc.) + calibrated 7nm/45nm/130nm PPA
   │  • Auto-partitions oversized parent modules (`> max_nodes_per_block`) & memoizes repeated lanes/ALUs
   │
   ▼
[1. RTL → Bit-Level Simple Operator Graph (SOG)]      (Yosys: proc → flatten → memory → techmap → ABC → JSON)
   │  • Technology-independent single-bit primitives ($_AND_, $_OR_, $_XOR_, $_NOT_, $_MUX_, $_DFF_*)
   │  • Cuts sequential feedback loops at DFF boundaries & excludes clock nets from data message passing
   │  • Vectorless Parker-McCluskey signal-probability (p1), toggle-rate (α), & glitch-skew propagation
   │  • Optional 100-cycle Icarus Verilog VCD toggle profiler (`activity_profiler.py`)
   │  • Extracts 27-dim per-node features + 56-dim global structural & switching-power features
   │
   ▼
[2. Multi-Task PPA Surrogate Stack + Foundation Transfer Learning]
   ├── Tabular Ensembles: Bagged LightGBM & XGBoost on 56 physics-activity SOG features
   ├── 6-Layer Endpoint-Aware Residual Bidirectional Circuit GNN (Pure PyTorch, zero PyG build issues):
   │     • Forward wave (Arrival Time / Switching) + Backward wave (Required Time / Fanout Load)
   │     • RTL-Timer per-endpoint arrival head + 4-temperature SmoothMax pooling (p50/p75/p90/max)
   │     • Virtual Global Node + OOD-clipped Residual Global-Skip + MC-Dropout epistemic uncertainty
   │     • `fine_tune()` transfers a CircuitNet 3.0 foundation checkpoint to any new PDK with <40 blocks
   └── Per-Target Validation-Optimized Log-Space Stacking Ensemble
   │
   ▼
[3. Early Design Space Exploration & Closed-Loop RTL Rewriting]
   ├── Screen 10×–100× RTL microarchitectures upfront via Pareto + uncertainty acquisition
   ├── Gemini RTL Rewriter proposes targeted structural edits from SOG critical-cone reports
   ├── Mandatory Correctness Gate: Yosys formal equivalence (`equiv_struct` + `equiv_induct`)
   │   + automatic 2,000-cycle Icarus Verilog dual-instantiation miter simulation fallback
   └── Top-K Pareto winners only → Ground-Truth OpenROAD / OpenSTA (NanGate45 / ASAP7) validation
```

---

## Verified Live Benchmark Results

### 1. Full-Corpus **CircuitNet 3.0** (`1,976` Unique Open-Source Designs, `1,117` Hardware Families)
Trained on Google Colab Tesla T4 GPU with strict **source-group-level leak-free splits** (`train: 1,456 / val: 264 / test: 256` completely unseen real silicon designs, supervised with exact post-route 45nm endpoint arrival quantiles `[p50, p75, p90, max]`, area, and power):

| Model (v2 — 27 Node / 56 Global Physics Features) | Target | **R²** | **MAE** | **MAPE (%)** | **Spearman ρ** | **Top-20 Recall** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **3-Seed Endpoint-Aware BiGNN** | Area (`um²`) | **0.9380** | **430.2** | 18.05% | 0.9531 | **80%** |
| **3-Seed Endpoint-Aware BiGNN** | Arrival Time (`ns`) | 0.7971 | **0.2708** | 30.28% | 0.8514 | **75%** |
| **3-Seed Endpoint-Aware BiGNN** | Total Power (`mW`) | 0.8136 | 4.7424 | 32.05% | 0.9278 | 60% |
| **LightGBM SOG (56d)** | Area (`um²`) | 0.8433 | 580.3 | 16.47% | 0.9549 | **80%** |
| **LightGBM SOG (56d)** | Arrival Time (`ns`) | 0.7670 | 0.2948 | 29.12% | 0.8535 | 70% |
| **LightGBM SOG (56d)** | Total Power (`mW`) | 0.8273 | **4.4309** | **27.31%** | 0.9263 | **65%** |
| **Stacked Ensemble v2 (LGB + XGB + 3-Seed BiGNN)** | Area (`um²`) | 0.8895 | 499.6 | **15.77%** | **0.9567** | **80%** |
| **Stacked Ensemble v2 (LGB + XGB + 3-Seed BiGNN)** | Arrival Time (`ns`) | **0.8004** | 0.2710 | 29.81% | **0.8562** | **75%** |
| **Stacked Ensemble v2 (LGB + XGB + 3-Seed BiGNN)** | Total Power (`mW`) | **0.8277** | 4.4577 | 28.43% | **0.9310** | 55% |

*v1 → v2 highlights on the exact same 256 unseen test designs:* **BiGNN Area `R²` jumped `0.840 → 0.938`** (`−38.9%` MAE), **BiGNN Power `R²` jumped `0.772 → 0.816`** (`ρ: 0.908 → 0.928`), **Timing Top-20 Recall climbed `70% → 75%`**, and **Stacked Area MAPE dropped to `15.77%` (`ρ = 0.957`)**.

### 2. Scaled **7nm FinFET (`ASAP7`) Real-Silicon Foundation** (`v3`) & Cross-Node Transfer

#### A. **v3 Scaled 7nm FinFET Foundation (`297` OpenROAD `26Q4` Designs Across `245` Unique Families)** (`scripts/run_v3_asap7_scale_and_riscv.py`)
Synthesized `239` diverse real open-source `CircuitNet 3.0` silicon families natively on **ASAP7 7nm** via 8-core OpenROAD `26Q4` + OpenSTA (`164.9s`) and combined with `58` parameterized blocks (`297` total → leak-free split `train: 211 / val: 34 / unseen test: 52` real 7nm hardware families). Comparing **v2 (38 synthetic train)** vs. **v3 (211 real+synthetic train)** on the exact same `52` unseen real 7nm silicon families:

| Model (`52` Unseen Real **ASAP7 7nm** Silicon Families) | **Area R² / MAPE / ρ / Top-10** | **Timing R² / MAPE / ρ / Top-5** | **Power R² / MAPE / ρ / Top-10** |
| :--- | :---: | :---: | :---: |
| *v2 Baseline (38 synthetic blocks only)* | 0.8111 / 26.0% / 0.976 / 90% | 0.3203 / 21.1% / 0.810 / 60% | 0.6109 / 37.5% / 0.965 / 70% |
| **v3 LightGBM SOG (56d)** | 0.7921 / 22.3% / 0.975 / 80% | 0.4391 / 24.3% / 0.798 / **80%** | 0.8192 / 41.5% / 0.953 / 90% |
| **v3 XGBoost SOG (56d)** | 0.7964 / 16.8% / 0.986 / 80% | 0.4424 / 23.6% / 0.818 / **80%** | **0.8421 / 19.6% / 0.986 / 90%** |
| **v3 3-Seed 45nm→7nm FT Endpoint BiGNN** | 0.9043 / **11.1% / 0.994 / 100%** | 0.4778 / 21.8% / **0.891 / 80%** | 0.7691 / 31.0% / 0.982 / **100%** |
| **v3 Stacked Ensemble (LGB + XGB + 3-Seed BiGNN)** | **0.9393** / 11.5% / 0.993 / 90% | **0.4838** / 22.4% / 0.863 / **80%** | 0.7744 / 31.0% / 0.985 / **100%** |

#### B. Few-Shot Cross-Node Transfer: **45nm Planar (`CircuitNet 3.0`) → 7nm FinFET (`ASAP7`)** (`scripts/run_asap7_transfer.py`)
Fine-tuning the pre-trained 6-layer Endpoint-Aware BiGNN on **only 38 target-PDK OpenROAD blocks** and evaluating **zero-shot on 12 completely unseen hardware families**:

| Model (12 Unseen **ASAP7 7nm FinFET** Blocks, `58/58` OpenROAD/OpenSTA) | **Area R² / MAPE / Top-5** | **Timing R² / MAPE / ρ / Top-5** | **Power R² / MAPE / ρ / Top-5** |
| :--- | :---: | :---: | :---: |
| **LightGBM SOG (7nm only, 38 train)** | 0.873 / 20.6% / 100% | 0.437 / 22.7% / 0.990 / 80% | 0.889 / 29.1% / 0.979 / 100% |
| **From-Scratch 6L BiGNN (7nm only)** | 0.467 / 35.5% / 80% | 0.517 / 29.5% / 0.820 / 80% | 0.636 / 66.7% / 0.972 / 100% |
| **45nm→7nm Fine-Tuned BiGNN** | 0.916 / 11.9% / **100%** | **0.9087 / 14.3% / 0.990 / 100%** | 0.648 / 64.5% / 0.940 / **100%** |
| **45nm→7nm Fine-Tuned Stacked (LGB + FT BiGNN)** | **0.9975 / 6.51% / 100%** | **0.9050 / 14.6% / 0.990 / 100%** | **0.9079 / 16.2% / 0.965 / 100%** |

#### C. Cross-Tool Transfer: **45nm (`CircuitNet 3.0`) → 45nm (`OpenROAD NanGate45`)** (`scripts/run_v2_benchmark.py`)
| Model (12 Unseen **NanGate45** Blocks) | **Area R² / MAPE** | **Timing R² / ρ / Top-5** | **Power R² / MAPE / ρ / Top-5** |
| :--- | :---: | :---: | :---: |
| **From-Scratch 6L BiGNN** *(38 samples only)* | −0.286 / 79.4% | 0.406 / 0.834 / 80% | 0.612 / 55.6% / 0.909 / 100% |
| **Fine-Tuned CircuitNet→OpenROAD BiGNN** | **0.9731 / 9.41%** | **0.679 / 0.975 / 100%** | 0.782 / 56.9% / 0.954 / **100%** |
| **Fine-Tuned Stacked Ensemble (LGB + FT BiGNN)** | **0.9773 / 9.62%** | **0.679 / 0.975 / 100%** | **0.885 / 25.8% / 0.986 / 100%** |

### 3. Closed-Loop RTL Rewriting Across Nodes (**45nm NanGate45** vs. **7nm FinFET ASAP7**)
Four cycle-accurate microarchitectural rewrites of `dot_l8_w8_chain` (`src/open_ppa/dse/demo_rewrites.py`) gated by equivalence checking and ranked pre-synthesis before ground-truth OpenROAD/OpenSTA synthesis. **Notably, the optimal RTL microarchitecture flipped between 45nm and 7nm — and each node-calibrated surrogate predicted the exact #1 and #2 silicon winners before synthesis ran:**

| Variant | SOG Depth | **45nm Pred → True AT** | **45nm Area / Delay Δ** | **7nm Pred → True AT (Fmax)** | **7nm Area / Delay Δ** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_chain` | 46 | `1.618 → 1.801 ns` | `4,156 um²` (base) | `1.192 → 1.247 ns` (`0.80 GHz`) | `294 um²` (base) |
| **`balanced_width_pruned_tree`** | 39 | **`1.403 → 1.312 ns` (#1)** | `4,162 um²` (**−27.2%**) | `1.030 → 0.860 ns` (`1.16 GHz`) | `292 um²` (−31.0%) |
| **`split_byte_parallel_tree`** | **35** | **`1.418 → 1.336 ns` (#2)** | `4,171 um²` (**−25.8%**) | **`0.964 → 0.815 ns` (#1, `1.23 GHz`)** | `294 um²` (**−34.6% / +53% Fmax**) |
| **`wallace_csa_3_2_tree`** | 41 | `1.515 → 1.416 ns` | `4,170 um²` (−21.4%) | **`0.971 → 0.822 ns` (#2, `1.22 GHz`)** | **`289 um²`** (**−34.1%**, smallest) |
| `csa_4_2_symmetric_tree` | 41 | `1.521 → 1.338 ns` | `4,162 um²` (−25.7%) | `0.981 → 0.875 ns` (`1.14 GHz`) | `290 um²` (−29.8%) |

### 4. Four Multi-Module SystemVerilog RISC-V Cores on **7nm FinFET (`ASAP7`)** with Native `read_slang` (`Yosys 0.72`)

Evaluated **zero-shot** with our **v3 7nm FinFET Foundation Surrogate**, built-in `read_slang` (`sv-elab` IEEE 1800-2017/2023), 8-core parallel hierarchical auto-partitioner, and analytical 7nm SRAM macro engine (`scripts/run_v3_asap7_scale_and_riscv.py`, `scripts/run_v3_ibex_and_ariane_fast.py`):

| Multi-Module RISC-V Core (Zero-Shot, **ASAP7 7nm**) | Frontend | Runtime (Surrogate vs OpenROAD) | Pred → True Logic Area (Err) | SRAM Auto-Detected | Key Architectural Hotspots Found |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`KMHv3_CoreSlice.sv`** *(Kunminghu-v3 OoO + Vector)* | `read_slang` / `read_verilog` | **`3.33s`** vs `15.31s` (**4.6×**) | **`1,817.2 → 1,836.0 um²` (1.0%)** *(2.4% via `read_slang`)* | `4× SRAMTemplate_*` (`320 Kb`, `16,174 um²`) | `KMHv3_IntAlu64` (crit AT **`8.2%`** err), `YunSuan_VecLane` (`5.3%` AT / `0.5%` pwr) |
| **Real `lowRISC Ibex`** *(ORFS `ibex_sv`, 22 `.sv` files)* | **`read_slang`** *(native SV)* | **`5.97s`** vs `358.17s` (**60.0×**) | **`1,454.4 → 1,727.0 um²` (15.8%)** | — *(pure FF regfile)* | `ibex_register_file_ff` (#1 area/pwr), **`ibex_ex_block`** (#1 critical timing) |
| **Real `ORFS riscv32i`** *(24 unmodified `.v` files)* | `read_verilog` | **`2.83s`** vs `8.04s` (**2.8×**) | `596.2 → 791.0 um²` (24.6%) | `4× fakeram7_256x32` (`32 Kb`, `1,519 um²`) | `datapath` (`6,320` nodes, #1 area & timing) vs `controller` (`145` nodes) |
| **Real 64-Bit `OpenHW CVA6 / Ariane136`** *(Linux RV64GC)* | `read_verilog` | **`169.8s`** *(8-core parallel, `5.6×` speedup)* | `9,123–9,332 um²` logic (`32,646–32,855 um²` total) | **`25` macros (`533 Kb`, `23,523 um²`, 71.6%)** | `tlb (×2)`, `btb_64`, `scoreboard`, `ariane_regfile_64`, `cache_ctrl (×3)`, crit **`alu`** |

#### A. Block-by-Block Zero-Shot Validation on `KMHv3_CoreSlice.sv` (**v3 7nm Foundation** vs. **OpenROAD `26Q4`**)
v3's 297-design real-silicon 7nm foundation cut total logic area roll-up error from **`5.5% → 1.0%`** (`1,817.2` vs `1,836.0 um²`), logic power error `7.5%`, critical-path AT error `8.2%`, and slashed small control-block errors (`IssueQueueArbiter`: `66.5% → 14.4%`, `DecodeUnit`: `16.8% → 6.0%` area & `1.8%` timing):

| Unique Logic Module | Inst | Pred → True Area (`1×`) | Area Err | Pred → True AT (`ns`) | AT Err | Pred → True Power (`1×`, `mW`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KMHv3_IntAlu64`** *(Critical)* | `×4` | `225.7 → 242.0 um²` | **6.7%** | `2.936 → 2.714 ns` | **8.2%** | `0.604 → 0.781 mW` |
| **`KMHv3_YunSuan_VecLane`** | `×4` | `131.7 → 122.0 um²` | **8.0%** | `1.219 → 1.157 ns` | **5.3%** | **`0.466 → 0.468 mW`** (**0.5%**) |
| **`KMHv3_IntMul16`** | `×2` | **`161.6 → 160.0 um²`** | **1.0%** | `1.082 → 0.969 ns` | **11.7%** | `0.560 → 0.469 mW` |
| **`KMHv3_DecodeUnit`** | `×1` | `24.4 → 26.0 um²` | **6.0%** | **`0.453 → 0.461 ns`** | **1.8%** | **`0.149 → 0.153 mW`** (**3.0%**) |
| `KMHv3_LsuAddrCam` | `×1` | `28.3 → 24.0 um²` | 18.1% | `0.518 → 0.254 ns` | 103.4% | `0.107 → 0.034 mW` |
| `KMHv3_IssueQueueArbiter` | `×1` | `11.4 → 10.0 um²` | **14.4%** | `0.331 → 0.171 ns` | 94.3% | `0.037 → 0.028 mW` |

#### B. Real Production Silicon Core Validation: **lowRISC Ibex (`ibex_sv`)** & Timing Boundary Analysis
- Parsing all 22 unmodified IEEE 1800-2017 `.sv` files (`ibex_pkg.sv`, `ibex_alu.sv`, `ibex_ex_block.sv`, `ibex_cs_registers.sv`, `ibex_register_file_ff.sv`) natively via **`read_slang`**, our hierarchical surrogate predicted the complete CPU in **`5.97s`** vs **`358.17s`** OpenROAD `26Q4` (**`60.0×` faster**), hitting **`15.8%` zero-shot Area error** (`1,454.4` vs `1,727.0 um²`) and `34.1%` vectorless Power error (`2.48` vs `3.76 mW`), while automatically identifying `ibex_register_file_ff` (`498.8 um²`) as the #1 area/power block and `ibex_ex_block` (`2.74 ns`, `6,212` nodes) as the #1 timing bottleneck.
- **Timing Boundary Note (Honest Finding):** Hierarchical block-level timing tracks **deeply pipelined cores** with registered module boundaries (`KMHv3_CoreSlice`: **`8.2%`** worst-block AT error) closely, but underestimates post-synthesis timing on **unpipelined / 2-stage cores** (`ORFS riscv32i` single-cycle `controller→datapath` `6.01 ns` vs `2.59 ns`; `lowRISC Ibex` 2-stage `ID→EX→WB` `5.44 ns` vs `2.77 ns`) where combinational paths chain across submodule boundaries and encounter unbuffered high-fanout control nets prior to OpenROAD `repair_design`.

#### Turnkey CLI for Full XiangShan Kunminghu-v3 RTL (`XSCore` / `XSTop`)
```bash
# Point directly at Chisel/CIRCT-generated Kunminghu-v3 SystemVerilog RTL:
python scripts/predict_kunminghu.py \
  --rtl-dir /path/to/XiangShan/build/rtl \
  --top XSCore \
  --pdk asap7 \
  --clock-ns 0.33 \
  --checkpoint /path/to/asap7_v3_gnn_s42.pt \
  --dataset-pkl /path/to/dataset_asap7_v3_real.pkl \
  --out kunminghu_v3_asap7_ppa.json
```

---

## Quick Start

### Option 1: 1-Click Google Colab (Recommended — No Local EDA Setup Required)
1. Click the **Open in Colab** badge at the top of this README (opens [`notebooks/OpenPPA_Colab_Ultra.ipynb`](notebooks/OpenPPA_Colab_Ultra.ipynb)).
2. Select **Runtime → Change runtime type → GPU (`T4` / `L4` / `A100`)**.
3. Run Cells 1–8 top to bottom (or run `python scripts/run_v2_benchmark.py` to reproduce the full v2 CircuitNet 3.0 + Cross-PDK Transfer Learning benchmark directly).

### Option 2: Local Development (Python 3.10+)
```bash
git clone https://github.com/ajayasai/open-ppa-surrogate.git
cd open-ppa-surrogate
pip install -e ".[ml,datasets,gemini,dev]"
pytest -v
```

---

## Repository Structure

```text
open-ppa-surrogate/
├── scripts/
│   ├── colab_setup_eda.sh              # Native Linux/Colab installer for Yosys, OpenROAD, NanGate45 & ASAP7 (LEF+LIB)
│   ├── run_v2_benchmark.py             # Reproducible CircuitNet 3.0 v2 + NanGate45 transfer-learning benchmark
│   ├── run_asap7_transfer.py           # Reproducible 45nm -> 7nm FinFET (ASAP7) cross-node transfer & rewrite benchmark
│   ├── run_kunminghu_benchmark.py      # Live 7nm ASAP7 validation on Kunminghu-v3 SV core slice & ORFS riscv32i core
│   ├── run_v3_asap7_scale_and_riscv.py # v3 297-design 7nm real-silicon foundation trainer & 4-core RISC-V suite
│   ├── run_v3_ibex_and_ariane_fast.py  # Native read_slang lowRISC Ibex SV (60x speedup) & parallel Ariane136 validation
│   └── predict_kunminghu.py            # Turnkey CLI for hierarchical PPA + SRAM estimation on XiangShan Kunminghu-v3 RTL
├── notebooks/
│   └── OpenPPA_Colab_Ultra.ipynb    # End-to-end Colab notebook (synthetic sweep, CircuitNet 3.0, DSE, Rewriter)
├── src/open_ppa/
│   ├── sog/                         # Yosys/slang SOG runner, SRAM macro model, hierarchical partitioner & 56d features
│   ├── eda/                         # OpenROAD/OpenSTA oracle (multi-group STA), formal/miter verifier, VCD profiler
│   ├── data/                        # Parameterized RTL suite, live CircuitNet 3.0 endpoint loader, group splits
│   ├── models/                      # LightGBM/XGBoost ensembles, 6L Endpoint-Aware BiGNN + `fine_tune()`
│   └── dse/                         # Pareto frontier, log-space stacked ensemble, two-tier DSE, Gemini rewriter
└── tests/                           # 17 pytest checks covering SOG, SRAM/hierarchy, slang, OpenSTA, CircuitNet, & DSE
```

---

## License

MIT License — see [LICENSE](LICENSE).
