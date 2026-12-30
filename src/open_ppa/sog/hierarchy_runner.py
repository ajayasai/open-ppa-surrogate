"""Hierarchical Auto-Partitioner & Core-Level PPA Roll-Up for large RISC-V / SoC designs.

Designed for server-class processor hierarchies like XiangShan Kunminghu-v3 (`XSCore` / `XSTop`)
and multi-module SystemVerilog cores (e.g., lowRISC Ibex, CVA6):
1. Elaborates the hierarchy via Yosys (`read_slang` / `read_verilog -sv`) WITHOUT flattening
   millions of gates into a single graph.
2. Detects and blackboxes SRAM macro instances (`SRAMTemplate_*`, `fakeram*`, etc.), scoring them
   with calibrated analytical macro models (`sram_macros.py`).
3. Recursively partitions oversized parent modules (`> max_nodes_per_block`) into logic submodules,
   memoizing repeated module types (e.g., 4x Vector lanes or 8x ALUs) so identical blocks are
   extracted and predicted only once.
4. Rolls up full-core Area, Power (Logic + SRAM breakdown), Worst Arrival Time (+ top-level
   interconnect wire margin), and ranked PPA hotspot tables.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Optional, Protocol, Sequence

import numpy as np

from open_ppa.sog.features import extract_global_features
from open_ppa.sog.graph_builder import build_sog_from_yosys_json, load_sog_json
from open_ppa.sog.sram_macros import (
    SRAMMacroPPA,
    estimate_sram_macro_ppa,
    is_sram_module,
    parse_sram_geometry,
)
from open_ppa.sog.yosys_runner import (
    elaborate_hierarchy_json,
    json_module_to_sog_json,
    rtl_to_sog_json,
)

if TYPE_CHECKING:
    from open_ppa.data.dataset import PPADatasetSample


class SurrogateLike(Protocol):
    def predict(self, samples: Sequence[PPADatasetSample]) -> tuple[np.ndarray, np.ndarray]:
        ...


@dataclass
class LogicBlockEstimate:
    module_name: str
    instance_count: int
    sog_nodes: int
    sog_max_depth: int
    per_inst_area_um2: float
    total_area_um2: float
    pred_arrival_ns: float
    per_inst_power_mw: float
    total_power_mw: float
    uncertainty_area_um2: float = 0.0
    uncertainty_at_ns: float = 0.0
    uncertainty_power_mw: float = 0.0


@dataclass
class HierarchicalPPAReport:
    top_module: str
    pdk: str
    clock_period_ns: float
    frontend_used: str
    total_area_um2: float
    logic_area_um2: float
    sram_area_um2: float
    total_power_mw: float
    logic_power_mw: float
    sram_power_mw: float
    worst_block_arrival_ns: float
    interconnect_margin_ns: float
    estimated_core_arrival_ns: float
    estimated_fmax_ghz: float
    critical_block: str
    total_logic_instances: int
    unique_logic_modules: int
    total_sram_macros: int
    total_sram_kbits: float
    logic_blocks: list[LogicBlockEstimate] = field(default_factory=list)
    sram_macros: list[SRAMMacroPPA] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_root_module(modules: dict[str, Any], top_module: Optional[str]) -> str:
    if top_module and top_module in modules:
        return top_module
    for name, m in modules.items():
        attrs = m.get("attributes", {})
        if str(attrs.get("top", "")).strip("0") == "1" or attrs.get("top") == 1:
            return name
    # Fallback: module never instantiated by another module, with most cells
    instantiated = set()
    for m in modules.values():
        for c in m.get("cells", {}).values():
            instantiated.add(c.get("type", ""))
    roots = [n for n in modules if n not in instantiated]
    candidates = roots or list(modules.keys())
    return max(candidates, key=lambda k: len(modules[k].get("cells", {})))


def _estimate_module_cell_complexity(
    mod_name: str,
    modules: dict[str, Any],
    sram_mod_names: set[str],
    memo: dict[str, int],
    visiting: set[str],
) -> int:
    """Quick recursive primitive-cell estimate to decide whether a module needs partitioning."""
    if mod_name in memo:
        return memo[mod_name]
    if mod_name in sram_mod_names or mod_name not in modules or mod_name in visiting:
        return 0
    visiting.add(mod_name)
    total = 0
    for cdata in modules[mod_name].get("cells", {}).values():
        ctype = cdata.get("type", "")
        if ctype in sram_mod_names:
            continue
        if ctype in modules:
            total += _estimate_module_cell_complexity(ctype, modules, sram_mod_names, memo, visiting)
        else:
            # Coarse Yosys operators ($mul, $add) expand to ~32-256 bit-level SOG nodes
            if "$mul" in ctype or "$div" in ctype:
                total += 160
            elif "$add" in ctype or "$sub" in ctype or "$shift" in ctype:
                total += 40
            elif ctype.startswith("$"):
                total += 8
            else:
                total += 2
    visiting.discard(mod_name)
    memo[mod_name] = total
    return total


def analyze_hierarchy_from_json(
    hier_data: dict[str, Any],
    top_module: Optional[str] = None,
    max_nodes_per_block: int = 25000,
    pdk: str = "asap7",
    clock_period_ns: float = 0.5,
) -> tuple[str, dict[str, int], list[SRAMMacroPPA], set[str]]:
    """Partition an unflattened Yosys hierarchy JSON into:
    - `top_name`: resolved top module
    - `logic_leaf_counts`: `{module_name: total_instance_count}` for leaf logic blocks `<= max_nodes_per_block`
    - `sram_macros`: priced `SRAMMacroPPA` records for every detected SRAM instance
    - `sram_module_types`: set of module names to blackbox during SOG extraction
    """
    modules = hier_data.get("modules", {})
    if not modules:
        raise ValueError("Hierarchy JSON contains no 'modules'.")
    top_name = _select_root_module(modules, top_module)

    # Identify all SRAM module types (defined as blackbox OR matching SRAM naming/params)
    sram_mod_types: set[str] = set()
    for mname, mdata in modules.items():
        if is_sram_module(mname):
            sram_mod_types.add(mname)
        for cdata in mdata.get("cells", {}).values():
            ctype = cdata.get("type", "")
            if not ctype.startswith("$") and is_sram_module(ctype, cdata.get("parameters")):
                sram_mod_types.add(ctype)

    complexity_memo: dict[str, int] = {}
    logic_leaf_counts: dict[str, int] = defaultdict(int)
    sram_macros: list[SRAMMacroPPA] = []

    def _walk(mod_name: str, inst_path: str, depth: int) -> None:
        mdata = modules.get(mod_name)
        if mdata is None:
            return
        cells = mdata.get("cells", {})
        child_submods: list[tuple[str, str, dict[str, Any]]] = []
        has_own_logic = False

        for cname, cdata in cells.items():
            ctype = cdata.get("type", "")
            if ctype in sram_mod_types:
                pwidths = {p: len(bits) for p, bits in cdata.get("connections", {}).items()}
                geom = parse_sram_geometry(ctype, cdata.get("parameters"), port_widths=pwidths)
                sram_macros.append(
                    estimate_sram_macro_ppa(
                        instance_name=f"{inst_path}.{cname}",
                        geometry=geom,
                        pdk=pdk,
                        clock_period_ns=clock_period_ns,
                    )
                )
            elif ctype in modules:
                child_submods.append((cname, ctype, cdata))
            else:
                has_own_logic = True

        est_size = _estimate_module_cell_complexity(
            mod_name, modules, sram_mod_types, complexity_memo, set()
        )
        # Partition if module exceeds max_nodes_per_block OR is top-level wrapper containing children/SRAMs
        should_split = bool(child_submods) and (
            est_size > max_nodes_per_block or (depth == 0 and (len(child_submods) >= 2 or bool(sram_macros)))
        )

        if should_split:
            for cname, ctype, _ in child_submods:
                _walk(ctype, f"{inst_path}.{cname}", depth + 1)
            # If parent also contains non-trivial glue logic, account for its own leaf count
            if has_own_logic and not child_submods:
                logic_leaf_counts[mod_name] += 1
        else:
            if est_size > 0 or has_own_logic:
                logic_leaf_counts[mod_name] += 1

    _walk(top_name, top_name, depth=0)
    return top_name, dict(logic_leaf_counts), sram_macros, sram_mod_types


def predict_hierarchical_ppa(
    rtl_files: Iterable[str | Path],
    surrogate: SurrogateLike,
    top_module: Optional[str] = None,
    pdk: str = "asap7",
    clock_period_ns: float = 0.5,
    max_nodes_per_block: int = 25000,
    include_dirs: Optional[Iterable[str | Path]] = None,
    defines: Optional[dict[str, str]] = None,
    use_slang: Literal["auto", "always", "never"] = "auto",
    yosys_bin: str = "yosys",
    work_dir: Optional[str | Path] = None,
) -> HierarchicalPPAReport:
    """End-to-end hierarchical PPA prediction for large multi-module SystemVerilog/Verilog cores.

    1. Elaborates hierarchy cleanly via `yosys-slang` (`read_slang`) or `read_verilog -sv`.
    2. Detects & models all SRAM macros (`SRAMTemplate_*`, `fakeram*`, etc.).
    3. Auto-partitions oversized parent modules and deduplicates repeated logic block types.
    4. Runs SOG extraction + `surrogate.predict(...)` on unique logic submodules.
    5. Rolls up full-core Area, Power, Arrival Time (+ Rent/wire interconnect margin), and Fmax.
    """
    rtl_list = [Path(p) for p in rtl_files]
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    run_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        hier_json_path = run_dir / "hierarchy.json"
        hier_res = elaborate_hierarchy_json(
            rtl_files=rtl_list,
            output_json=hier_json_path,
            top_module=top_module,
            include_dirs=include_dirs,
            defines=defines,
            use_slang=use_slang,
            yosys_bin=yosys_bin,
        )
        hier_data = json.loads(hier_json_path.read_text(encoding="utf-8"))
        top_name, logic_counts, sram_macros, sram_types = analyze_hierarchy_from_json(
            hier_data,
            top_module=top_module,
            max_nodes_per_block=max_nodes_per_block,
            pdk=pdk,
            clock_period_ns=clock_period_ns,
        )

        # Extract SOG once per unique logic submodule type in parallel (memoized & multi-core!)
        from open_ppa.data.dataset import PPADatasetSample

        sorted_items = sorted(logic_counts.items())
        prefer_sub_json = len(sorted_items) > 6 or hier_res.frontend_used == "sv2v+read_verilog"

        def _extract_one(item: tuple[int, tuple[str, int]]):
            idx, (mod_name, count) = item
            safe_mod = re.sub(r"[^A-Za-z0-9_.-]+", "_", mod_name).strip("_")[:96] or f"blk_{idx}"
            sog_json = run_dir / f"sog_{idx}_{safe_mod}.json"
            sog = None
            if not prefer_sub_json and not mod_name.startswith("$"):
                try:
                    rtl_to_sog_json(
                        rtl_files=rtl_list,
                        output_json=sog_json,
                        top_module=mod_name,
                        include_dirs=include_dirs,
                        defines=defines,
                        use_slang=use_slang,
                        blackbox_modules=sram_types,
                        yosys_bin=yosys_bin,
                    )
                    sog = load_sog_json(sog_json, top_module=mod_name)
                except Exception:
                    sog = None

            if sog is None:
                try:
                    json_module_to_sog_json(
                        hier_data=hier_data,
                        module_name=mod_name,
                        output_json=sog_json,
                        blackbox_modules=sram_types,
                        yosys_bin=yosys_bin,
                    )
                    sog = load_sog_json(sog_json, top_module="openppa_leaf_top")
                except Exception:
                    # Final fallback: build SOG directly from the elaborated module inside hierarchy.json
                    sog = build_sog_from_yosys_json(hier_data, top_module=mod_name)

            if sog.num_nodes == 0:
                return None
            feats = extract_global_features(sog, clock_period_ns=clock_period_ns)
            samp = PPADatasetSample(
                design_id=mod_name,
                source_group=mod_name,
                sog=sog,
                global_features=feats,
                targets=np.zeros(3, dtype=np.float32),
                clock_period_ns=clock_period_ns,
            )
            max_d = int(np.max(sog.fwd_depth)) if sog.num_nodes else 0
            return samp, (mod_name, count, sog.num_nodes, max_d)

        n_workers = max(1, min(len(sorted_items), os.cpu_count() or 2, 8))
        unique_samples: list[PPADatasetSample] = []
        unique_meta: list[tuple[str, int, int, int]] = []  # (mod_name, inst_count, nodes, depth)
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for res in pool.map(_extract_one, enumerate(sorted_items)):
                    if res is not None:
                        unique_samples.append(res[0])
                        unique_meta.append(res[1])
        else:
            for item in enumerate(sorted_items):
                res = _extract_one(item)
                if res is not None:
                    unique_samples.append(res[0])
                    unique_meta.append(res[1])

        logic_blocks: list[LogicBlockEstimate] = []
        if unique_samples:
            preds, stds = surrogate.predict(unique_samples)
            for (mod_name, count, n_nodes, max_d), mu, sd in zip(unique_meta, preds, stds):
                area_1 = float(mu[0])
                at_1 = float(mu[1])
                pwr_1 = float(mu[2])
                logic_blocks.append(
                    LogicBlockEstimate(
                        module_name=mod_name,
                        instance_count=count,
                        sog_nodes=n_nodes,
                        sog_max_depth=max_d,
                        per_inst_area_um2=round(area_1, 2),
                        total_area_um2=round(area_1 * count, 2),
                        pred_arrival_ns=round(at_1, 4),
                        per_inst_power_mw=round(pwr_1, 5),
                        total_power_mw=round(pwr_1 * count, 5),
                        uncertainty_area_um2=round(float(sd[0]), 2),
                        uncertainty_at_ns=round(float(sd[1]), 4),
                        uncertainty_power_mw=round(float(sd[2]), 5),
                    )
                )

        # Roll up full core / subsystem PPA
        logic_area = sum(b.total_area_um2 for b in logic_blocks)
        sram_area = sum(m.area_um2 for m in sram_macros)
        total_area = logic_area + sram_area

        logic_pwr = sum(b.total_power_mw for b in logic_blocks)
        sram_pwr = sum(m.total_power_mw for m in sram_macros)
        total_pwr = logic_pwr + sram_pwr

        worst_at = 0.0
        crit_block = top_name
        for b in logic_blocks:
            if b.pred_arrival_ns > worst_at:
                worst_at = b.pred_arrival_ns
                crit_block = b.module_name
        for m in sram_macros:
            if m.access_time_ns > worst_at:
                worst_at = m.access_time_ns
                crit_block = f"{m.instance_name} ({m.module_name})"

        # First-order top-level inter-block wire RC delay margin scaling with sqrt(core_area)
        # Calibrated to ~0.0008 ns/um at 7nm FinFET and ~0.0005 ns/um at 45nm (only when >1 block)
        n_total_blocks = sum(b.instance_count for b in logic_blocks) + len(sram_macros)
        k_wire = 0.0008 if pdk.lower() == "asap7" else 0.0005
        wire_margin = (k_wire * math.sqrt(max(total_area, 0.0))) if n_total_blocks > 1 else 0.0
        core_at = worst_at + wire_margin
        fmax_ghz = 1.0 / max(core_at, 1e-4)

        logic_blocks.sort(key=lambda b: -b.total_area_um2)
        return HierarchicalPPAReport(
            top_module=top_name,
            pdk=pdk,
            clock_period_ns=clock_period_ns,
            frontend_used=hier_res.frontend_used,
            total_area_um2=round(total_area, 2),
            logic_area_um2=round(logic_area, 2),
            sram_area_um2=round(sram_area, 2),
            total_power_mw=round(total_pwr, 5),
            logic_power_mw=round(logic_pwr, 5),
            sram_power_mw=round(sram_pwr, 5),
            worst_block_arrival_ns=round(worst_at, 4),
            interconnect_margin_ns=round(wire_margin, 4),
            estimated_core_arrival_ns=round(core_at, 4),
            estimated_fmax_ghz=round(fmax_ghz, 3),
            critical_block=crit_block,
            total_logic_instances=sum(b.instance_count for b in logic_blocks),
            unique_logic_modules=len(logic_blocks),
            total_sram_macros=len(sram_macros),
            total_sram_kbits=round(sum(m.total_bits for m in sram_macros) / 1024.0, 2),
            logic_blocks=logic_blocks,
            sram_macros=sram_macros,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
