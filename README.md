# OpenPPA Surrogate — Open-Source RTL-Stage PPA Intelligence & Early DSE Platform

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ajayasai/open-ppa-surrogate/blob/main/notebooks/OpenPPA_Colab_Ultra.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source replication of **RTL-stage Power, Performance, and Area (PPA) intelligence** — inspired by **MasterRTL**, **RTL-Timer**, **CircuitNet 3.0**, and **RTLRewriter** — engineered to run end-to-end on **Google Colab** (zero Docker required) using **Yosys**, **OpenROAD / OpenSTA**, **Icarus Verilog**, **PyTorch**, **LightGBM/XGBoost**, and **Gemini**.

---

## Architecture: Two-Tier Early-PPA Funnel

```text
RTL Source (.v / .sv) + Target Clock Period
   │
   ▼
[1. RTL → Bit-Level Simple Operator Graph (SOG)]      (Yosys: proc → flatten → techmap → ABC → JSON)
   │  • Technology-independent single-bit primitives ($_AND_, $_OR_, $_XOR_, $_NOT_, $_MUX_, $_DFF_*)
   │  • Cuts sequential feedback loops at DFF boundaries & excludes clock nets from data message passing
   │  • Extracts 23-dim per-node features + 48-dim MasterRTL global structural features
   │
   ▼
[2. Multi-Task PPA Surrogate Stack]                   (Runs in milliseconds on GPU/CPU)
   ├── Tabular Ensembles: Bagged LightGBM & XGBoost on 48 structural SOG features
   ├── 6-Layer Residual Bidirectional Circuit GNN (Pure PyTorch, zero PyG C++ wheel issues):
   │     • Forward message passing  (Arrival Time / Switching wave: PI/DFF-Q → DFF-D/PO)
   │     • Backward message passing (Required Time / Load wave:     PO/DFF-D → DFF-Q/PI)
   │     • Virtual Global Node + OOD-clipped Residual Global-Skip + MC-Dropout uncertainty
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
Trained on Google Colab Tesla T4 GPU with strict **source-group-level leak-free splits** (`train: 1,456 / val: 264 / test: 256` completely unseen real silicon designs, evaluated against post-route 45nm layout arrival time, area, and power):

| Model | Target | **R²** | **MAE** | **MAPE (%)** | **Spearman ρ** | **Top-20 Recall** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM SOG** | Area (`um²`) | 0.8386 | **563.7** | **16.26%** | 0.9535 | **80%** |
| **LightGBM SOG** | Arrival Time (`ns`) | 0.7636 | 0.2917 | 28.46% | 0.8583 | **70%** |
| **LightGBM SOG** | Total Power (`mW`) | **0.8274** | **4.2278** | **28.22%** | 0.9225 | **65%** |
| **XGBoost SOG** | Area (`um²`) | 0.8040 | 599.7 | 16.56% | **0.9547** | **80%** |
| **XGBoost SOG** | Arrival Time (`ns`) | 0.7493 | 0.2967 | 29.05% | 0.8532 | **70%** |
| **XGBoost SOG** | Total Power (`mW`) | 0.7977 | 4.5629 | 29.10% | **0.9283** | 55% |
| **6-Layer Residual BiGNN** | Area (`um²`) | 0.8396 | 703.6 | 20.37% | 0.9358 | 75% |
| **6-Layer Residual BiGNN** | Arrival Time (`ns`) | **0.8087** | **0.2633** | 28.83% | 0.8513 | **70%** |
| **6-Layer Residual BiGNN** | Total Power (`mW`) | 0.7717 | 5.2790 | 33.34% | 0.9079 | 50% |
| **Stacked Ensemble (Log-Blend)** | Area (`um²`) | **0.8887** | 583.4 | 17.24% | 0.9447 | **80%** |
| **Stacked Ensemble (Log-Blend)** | Arrival Time (`ns`) | 0.7967 | 0.2728 | **27.52%** | **0.8650** | **70%** |
| **Stacked Ensemble (Log-Blend)** | Total Power (`mW`) | 0.8227 | 4.6299 | 30.10% | 0.9169 | 55% |

### 2. Closed-Loop RTL Rewriting Verified on **OpenROAD `26Q4` + NanGate45** (`dot_l8_w8_chain`)
Four cycle-accurate microarchitectural rewrites (`src/open_ppa/dse/demo_rewrites.py`) gated by equivalence checking and scored pre-synthesis by the surrogate before ground-truth OpenROAD/OpenSTA synthesis (`clk = 2.5 ns`). **The RTL surrogate ranked the exact #1 and #2 true silicon winners before synthesis ran:**

| Variant | Equiv | SOG Depth | Pred AT (ns) | **True OpenROAD AT (ns)** | **Delay Δ** | **True Area (um²)** | **True Power (mW)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_chain` | — | 46 | 1.618 | 1.801 | baseline | 4,156.0 | 1.5936 |
| **`balanced_width_pruned_tree`** *(Surrogate #1)* | **PASS** | 39 | **1.403** | **1.312** | **−27.2%** (+37.3% Fmax) | 4,162.0 (+0.1%) | **1.5564 (−2.3%)** |
| **`split_byte_parallel_tree`** *(Surrogate #2)* | **PASS** | **35** | **1.418** | **1.336** | **−25.8%** | 4,171.0 (+0.4%) | 1.5616 (−2.0%) |
| `csa_4_2_symmetric_tree` | **PASS** | 41 | 1.521 | 1.338 | −25.7% | 4,162.0 (+0.1%) | 1.5807 (−0.8%) |
| `wallace_csa_3_2_tree` | **PASS** | 41 | 1.515 | 1.416 | −21.4% | 4,170.0 (+0.3%) | 1.5785 (−0.9%) |

---

## Quick Start

### Option 1: 1-Click Google Colab (Recommended — No Local EDA Setup Required)
1. Click the **Open in Colab** badge at the top of this README (opens [`notebooks/OpenPPA_Colab_Ultra.ipynb`](notebooks/OpenPPA_Colab_Ultra.ipynb)).
2. Select **Runtime → Change runtime type → GPU (`T4` / `L4` / `A100`)**.
3. Run Cells 1–8 top to bottom:
   * Cell 1 auto-clones this repository onto Colab's local SSD and mounts Google Drive for persistent checkpoints.
   * Cell 2 runs `scripts/colab_setup_eda.sh` to install `Yosys`, `ABC`, `EQY`, `Verilator`, `OpenROAD` (Ubuntu 24.04 `.deb`), and **NanGate45** (Liberty + Tech/Macro LEFs) + **ASAP7** libraries natively (no Docker).
   * Start with `DATASET_MODE = "synthetic_sweep"` (~2 min with `COMPACT_SYNTHETIC = True`), or switch to `DATASET_MODE = "circuitnet_3_0"` to download and train on `SKLP-EDA-LAB/CircuitNet3.0` from Hugging Face.
   * For Gemini RTL rewriting, either add `GEMINI_API_KEY` to Colab **Secrets** or use the exported Zero-API prompt pack.

### Option 2: Local Development (Python 3.10+)
```bash
git clone https://github.com/ajayasai/open-ppa-surrogate.git
cd open-ppa-surrogate
pip install -e ".[ml,datasets,gemini,dev]"
pytest -v
```
*(EDA tool execution via `yosys` / `openroad` / `iverilog` works natively on Linux and WSL2; pure Python/NumPy core modules and unit tests run on Windows/macOS/Linux.)*

---

## Repository Structure

```text
open-ppa-surrogate/
├── scripts/
│   └── colab_setup_eda.sh           # Native Linux/Colab installer for Yosys, OpenROAD, NanGate45 & ASAP7
├── notebooks/
│   └── OpenPPA_Colab_Ultra.ipynb    # End-to-end Colab notebook (synthetic sweep, CircuitNet 3.0, DSE, Rewriter)
├── src/open_ppa/
│   ├── sog/                         # Yosys SOG runner, STA-cut DAG builder, 48-dim feature & bottleneck extractor
│   ├── eda/                         # OpenROAD/OpenSTA oracle (with LEF auto-discovery) & formal/miter verifier
│   ├── data/                        # Parameterized RTL suite, live CircuitNet 3.0 loader, leak-free group splits
│   ├── models/                      # LightGBM/XGBoost ensembles, 6L Residual Bidirectional GNN, hardware metrics
│   └── dse/                         # Pareto frontier, log-space stacked ensemble, two-tier DSE, Gemini rewriter
└── tests/                           # Pytest suite covering SOG DAG math, CircuitNet/OpenSTA parsing, DSE, & notebook AST
```

---

## License

MIT License — see [LICENSE](LICENSE).
