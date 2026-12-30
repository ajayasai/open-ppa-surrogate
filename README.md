# OpenPPA Surrogate — Open-Source RTL-Stage PPA Intelligence & Early DSE Platform

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ajayasai/open-ppa-surrogate/blob/main/notebooks/OpenPPA_Colab_Ultra.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source replication of **RTL-stage Power, Performance, and Area (PPA) intelligence** — inspired by **MasterRTL**, **RTL-Timer**, **CircuitNet 3.0**, and **RTLRewriter** — engineered to run end-to-end on **Google Colab** (zero Docker required) using **Yosys**, **OpenROAD / OpenSTA**, **Icarus Verilog**, **PyTorch**, **LightGBM/XGBoost**, and **Gemini**.

---

## Architecture: Two-Tier Early-PPA Funnel (v2)

```text
RTL Source (.v / .sv) + Target Clock Period
   │
   ▼
[1. RTL → Bit-Level Simple Operator Graph (SOG)]      (Yosys: proc → flatten → techmap → ABC → JSON)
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

### 2. Cross-Node & Cross-Flow Transfer Learning (**CircuitNet 3.0 45nm Foundation** → **OpenROAD `26Q4`**)

Fine-tuning the pre-trained 6-layer Endpoint-Aware BiGNN on **only 38 target-PDK OpenROAD blocks** and evaluating **zero-shot on 12 completely unseen hardware families**:

#### A. True Cross-Node Transfer: **45nm Planar (`CircuitNet 3.0`) → 7nm FinFET (`ASAP7`)** (`scripts/run_asap7_transfer.py`)
| Model (12 Unseen **ASAP7 7nm FinFET** Blocks, `58/58` OpenROAD/OpenSTA) | **Area R² / MAPE / Top-5** | **Timing R² / MAPE / ρ / Top-5** | **Power R² / MAPE / ρ / Top-5** |
| :--- | :---: | :---: | :---: |
| **LightGBM SOG (7nm only, 38 train)** | 0.873 / 20.6% / 100% | 0.437 / 22.7% / 0.990 / 80% | 0.889 / 29.1% / 0.979 / 100% |
| **From-Scratch 6L BiGNN (7nm only)** | 0.467 / 35.5% / 80% | 0.517 / 29.5% / 0.820 / 80% | 0.636 / 66.7% / 0.972 / 100% |
| **45nm→7nm Fine-Tuned BiGNN** | 0.916 / 11.9% / **100%** | **0.9087 / 14.3% / 0.990 / 100%** | 0.648 / 64.5% / 0.940 / **100%** |
| **45nm→7nm Fine-Tuned Stacked (LGB + FT BiGNN)** | **0.9975 / 6.51% / 100%** | **0.9050 / 14.6% / 0.990 / 100%** | **0.9079 / 16.2% / 0.965 / 100%** |

#### B. Cross-Tool Transfer: **45nm (`CircuitNet 3.0`) → 45nm (`OpenROAD NanGate45`)** (`scripts/run_v2_benchmark.py`)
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
│   ├── colab_setup_eda.sh           # Native Linux/Colab installer for Yosys, OpenROAD, NanGate45 & ASAP7 (LEF+LIB)
│   ├── run_v2_benchmark.py          # Reproducible CircuitNet 3.0 v2 + NanGate45 transfer-learning benchmark
│   └── run_asap7_transfer.py        # Reproducible 45nm -> 7nm FinFET (ASAP7) cross-node transfer & rewrite benchmark
├── notebooks/
│   └── OpenPPA_Colab_Ultra.ipynb    # End-to-end Colab notebook (synthetic sweep, CircuitNet 3.0, DSE, Rewriter)
├── src/open_ppa/
│   ├── sog/                         # Yosys SOG runner, STA-cut DAG, Parker-McCluskey activity & 56d features
│   ├── eda/                         # OpenROAD/OpenSTA oracle, formal/miter verifier, Icarus VCD profiler
│   ├── data/                        # Parameterized RTL suite, live CircuitNet 3.0 endpoint loader, group splits
│   ├── models/                      # LightGBM/XGBoost ensembles, 6L Endpoint-Aware BiGNN + `fine_tune()`
│   └── dse/                         # Pareto frontier, log-space stacked ensemble, two-tier DSE, Gemini rewriter
└── tests/                           # 13 pytest checks covering SOG activity/DAG, VCD parser, CircuitNet, & DSE
```

---

## License

MIT License — see [LICENSE](LICENSE).
