"""Ingestion pipeline for CircuitNet 3.0 (ICLR 2026, Hugging Face SKLP-EDA-LAB/CircuitNet3.0).

Supports BOTH:
1. Live CircuitNet 3.0 (`circuitNetv3.zip`) layout:
   - `circuitNetv3/dataset/{RTL, Netlist, Final}` and `circuitNetv3/dataset_augment/{RTL, Netlist, Final}`
   - RTL filenames like `<id>.<design_name>.<clk_port>.v` matched to `Final/<id>_<design_name>/`
   - Per-instance `feature.json` (cellName, driveStrength, per-pin post-route delays) +
     `final_netlist.v` (post-route gate netlist for exact DAG critical-path arrival time!) +
     `power_summary.txt` (`Total Power: <val>`)
2. Flat summary `feature.json` layout (`{"area": ..., "AT": ..., "WNS": ...}`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class CircuitNetSample:
    """Single discovered design instance from CircuitNet 3.0."""

    design_id: str
    source_group: str
    rtl_path: Path
    feature_json_path: Optional[Path]
    power_summary_path: Optional[Path]
    area_um2: float
    arrival_time_ns: float
    wns_ns: float
    tns_ns: float
    total_power_mw: float
    clock_period_ns: float
    clock_port: str = "clk"
    endpoint_at_quantiles: Optional[tuple[float, float, float, float]] = None


def infer_source_group(design_id: str) -> str:
    """Strip numeric ID prefixes, `.e<k>` effort suffixes & AST-mutation suffixes for leak-free splits."""
    # Strip trailing CircuitNet 3.0 effort suffix (e.g., `1204_arbiter_IN_node.e6`)
    no_eff = re.sub(r"\.e[0-9]+$", "", design_id, flags=re.IGNORECASE)
    # Strip leading numeric index from CircuitNet 3.0 folder names like `2486_axi_traffic_gen`
    no_num = re.sub(r"^[0-9]+[_\.]", "", no_eff)
    # Strip augmentation suffixes (`_aug12`, `_mut3`, `_var1`, `_v2`, `_copy1`)
    cleaned = re.sub(r"(?:_aug|_mut|_var|_v|_copy)[0-9]+$", "", no_num, flags=re.IGNORECASE)
    return cleaned or design_id


def parse_power_summary(text: str) -> float:
    """Extract total power from a CircuitNet 3.0 / PrimeTime / OpenSTA `power_summary.txt`."""
    # Pattern 1: "Total Power = 1.2345e-03 W" or "Total Power: 1.74020673" (CircuitNet 3.0 mW)
    m_named = re.search(
        r"Total\s+Power\s*[:=]\s*([0-9eE.+\-]+)(?:\s*(mW|uW|nW|W)\b)?",
        text,
        re.IGNORECASE,
    )
    if m_named:
        val = float(m_named.group(1))
        unit = (m_named.group(2) or "").lower()
        if unit == "w":
            return val * 1e3
        if unit == "uw":
            return val * 1e-3
        if unit == "nw":
            return val * 1e-6
        # When unit is "mw" or omitted (CircuitNet 3.0 prints bare mW floats like 1.7402)
        return val

    # Pattern 2: Tabular "Total  <internal>  <switching>  <leakage>  <total>  100%"
    m_row = re.search(
        r"^\s*Total\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)",
        text,
        re.MULTILINE,
    )
    if m_row:
        val = float(m_row.group(4))
        if re.search(r"\(\s*mW\s*\)|unit.*mW", text, re.IGNORECASE):
            return val
        if re.search(r"\(\s*uW\s*\)|unit.*uW", text, re.IGNORECASE):
            return val * 1e-3
        return val * 1e3

    return 0.0


def _flatten_numeric_scalars(obj: Any, prefix: str = "", out: Optional[dict[str, float]] = None) -> dict[str, float]:
    """Recursively flatten nested summary dicts into scalar floats."""
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[str(k)] = float(v)
                out[key] = float(v)
            elif isinstance(v, str):
                try:
                    val = float(v)
                    out[str(k)] = val
                    out[key] = val
                except ValueError:
                    pass
            elif isinstance(v, dict):
                _flatten_numeric_scalars(v, key, out)
    return out


def _first_float(d: dict[str, Any], keys: tuple[str, ...], default: float = 0.0) -> float:
    flat = _flatten_numeric_scalars(d)
    for k in keys:
        if k in flat:
            return flat[k]
    lower_map = {k.lower(): v for k, v in flat.items()}
    for k in keys:
        lk = k.lower()
        if lk in lower_map:
            return lower_map[lk]
    return default


def _is_per_instance_feature_json(meta: dict[str, Any]) -> bool:
    """Detect CircuitNet 3.0 per-cell feature.json (`{inst_name: {"InstName": ..., "cellName": ...}}`)."""
    if not meta:
        return False
    first_val = next(iter(meta.values()))
    return isinstance(first_val, dict) and (
        "cellName" in first_val or "InstName" in first_val or "driveStrength" in first_val
    )


def _estimate_n45_cell_area_um2(cell_name: str, drive_strength: float) -> float:
    """Estimate FreePDK45/N45 standard cell footprint (um^2) from cellName + driveStrength."""
    c = cell_name.upper()
    ds = max(drive_strength, 1.0)
    scale = 1.0 + 0.35 * (ds - 1.0)
    if any(tok in c for tok in ("DFF", "SDFF", "LATCH", "TLAT", "DLH", "DLL")):
        return 4.52 * (1.0 + 0.20 * (ds - 1.0))
    if any(tok in c for tok in ("FA", "ADDF")):
        return 3.46 * scale
    if any(tok in c for tok in ("HA", "ADDH")):
        return 2.13 * scale
    if any(tok in c for tok in ("XOR", "XNOR", "MUX")):
        return 1.86 * scale
    if any(tok in c for tok in ("AOI", "OAI", "AO2", "OA2")):
        return 1.33 * scale
    if any(tok in c for tok in ("AND", "OR")):
        return 1.06 * scale
    if any(tok in c for tok in ("NAND", "NOR")):
        return 0.80 * scale
    if any(tok in c for tok in ("INV", "BUF", "CLKBUF")):
        return 0.53 * scale
    return 1.20 * scale


def _extract_instance_pin_delays(inst_meta: dict[str, Any]) -> tuple[dict[str, float], float]:
    """Parse per-pin worst post-route delay (ns) from CircuitNet 3.0 instance metadata."""
    pin_delays: dict[str, float] = {}
    worst = 0.0
    for k, v in inst_meta.items():
        if not k.startswith("Delay ") or not isinstance(v, str):
            continue
        vals = []
        for tok in v.split():
            if tok.upper() == "N/A":
                continue
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        if not vals:
            continue
        d_max = max(vals)
        worst = max(worst, d_max)
        m_pin = re.search(r"Pin:([^->\s]+)->", k)
        if m_pin:
            pin_delays[m_pin.group(1)] = max(pin_delays.get(m_pin.group(1), 0.0), d_max)
    return pin_delays, worst


# Regex for standard structural Verilog gate instantiation: `CELLTYPE inst_name ( .A(n1), .Y(n2) );`
_INST_RE = re.compile(
    r"^\s*([A-Za-z_]\w*)\s+(\\?\S+)\s*\((.*?)\)\s*;",
    re.MULTILINE | re.DOTALL,
)
_PIN_RE = re.compile(r"\.([A-Za-z_]\w*)\s*\(\s*([^)]+?)\s*\)")


def compute_post_route_metrics_from_circuitnet(
    meta: dict[str, Any],
    netlist_path: Optional[Path] = None,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Compute `(area_um2, worst_arrival_time_ns, endpoint_quantiles)` from CircuitNet 3.0
    per-instance `feature.json` + optional `final_netlist.v` using exact post-route cell delays.

    `endpoint_quantiles` returns `(p50, p75, p90, max)` arrival times across all register/PO
    timing endpoints for RTL-Timer-style dense endpoint supervision.
    """
    total_area = 0.0
    inst_delays: dict[str, tuple[dict[str, float], float]] = {}
    inst_is_seq: dict[str, bool] = {}
    inst_out_pins: dict[str, set[str]] = {}

    for inst_key, im in meta.items():
        if not isinstance(im, dict):
            continue
        cname = str(im.get("cellName", ""))
        try:
            ds = float(im.get("driveStrength", 1.0))
        except (TypeError, ValueError):
            ds = 1.0
        total_area += _estimate_n45_cell_area_um2(cname, ds)
        pin_d, worst_d = _extract_instance_pin_delays(im)
        inst_name = str(im.get("InstName", inst_key)).lstrip("\\")
        inst_delays[inst_name] = (pin_d, worst_d)
        cu = cname.upper()
        inst_is_seq[inst_name] = any(tok in cu for tok in ("DFF", "SDFF", "LATCH", "TLAT", "DLH", "DLL"))
        out_p = str(im.get("outputPin", "Y")).split()
        inst_out_pins[inst_name] = set(out_p) if out_p else {"Y", "Q", "QN", "ZN", "Z", "O", "CO", "S"}

    # Propagate exact post-route pin-to-pin delays over final_netlist.v combinational DAG
    worst_at = 0.0
    endpoint_arrivals: dict[str, float] = {}
    if netlist_path is not None and netlist_path.is_file():
        vtext = netlist_path.read_text(encoding="utf-8", errors="ignore")
        net_driver: dict[str, str] = {}
        inst_inputs: dict[str, list[tuple[str, str]]] = {}  # inst -> [(pin_name, net_name)]

        for m in _INST_RE.finditer(vtext):
            cell_type = m.group(1)
            if cell_type in ("module", "wire", "input", "output", "inout", "assign", "reg"):
                continue
            iname = m.group(2).lstrip("\\")
            body = m.group(3)
            out_pins = inst_out_pins.get(iname, {"Y", "Q", "QN", "ZN", "Z", "O", "CO", "S"})
            in_list: list[tuple[str, str]] = []
            for pm in _PIN_RE.finditer(body):
                pname = pm.group(1)
                net = pm.group(2).strip().lstrip("\\")
                if not net or net.startswith("1'b"):
                    continue
                if pname in out_pins:
                    net_driver[net] = iname
                else:
                    in_list.append((pname, net))
            inst_inputs[iname] = in_list
            if iname not in inst_is_seq:
                cu = cell_type.upper()
                inst_is_seq[iname] = any(tok in cu for tok in ("DFF", "SDFF", "LATCH", "TLAT"))

        # Build combinational adjacency (cut at sequential cells!)
        adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        indeg: dict[str, int] = defaultdict(int)
        comb_nodes = [n for n in inst_inputs if not inst_is_seq.get(n, False)]
        comb_set = set(comb_nodes)

        for dst, pin_nets in inst_inputs.items():
            dst_pin_d, dst_worst_d = inst_delays.get(dst, ({}, 0.05))
            is_dst_comb = dst in comb_set
            for pname, net in pin_nets:
                src = net_driver.get(net)
                if src is None or src == dst:
                    continue
                arc_delay = dst_pin_d.get(pname, dst_worst_d) if is_dst_comb else 0.0
                if src in comb_set:
                    adj[src].append((dst, arc_delay))
                    if is_dst_comb:
                        indeg[dst] += 1
                else:
                    # Launched from DFF Q (startpoint)
                    adj[src].append((dst, arc_delay))

        # Topological longest-path STA propagation
        arrival: dict[str, float] = {}
        q: deque[str] = deque()
        for n in inst_inputs:
            if inst_is_seq.get(n, False):
                arrival[n] = 0.0
                q.append(n)
            elif indeg[n] == 0:
                _, wd = inst_delays.get(n, ({}, 0.05))
                arrival[n] = wd
                q.append(n)

        while q:
            u = q.popleft()
            u_at = 0.0 if inst_is_seq.get(u, False) else arrival.get(u, 0.0)
            if u_at > worst_at:
                worst_at = u_at
            outs = adj.get(u, ())
            if not outs and u in comb_set and u_at > 0.0:
                # Primary-output combinational sink
                endpoint_arrivals[u] = max(endpoint_arrivals.get(u, 0.0), u_at)
            for v, arc_d in outs:
                cand = u_at + arc_d
                if v in comb_set:
                    if cand > arrival.get(v, 0.0):
                        arrival[v] = cand
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
                else:
                    # Capture at DFF D-pin
                    endpoint_arrivals[v] = max(endpoint_arrivals.get(v, 0.0), cand)
                    if cand > worst_at:
                        worst_at = cand

    if worst_at <= 0.0 and inst_delays:
        # Fallback if netlist wasn't present: sum of top-5% cell delays as rough proxy
        all_d = sorted((wd for _, wd in inst_delays.values() if wd > 0.0), reverse=True)
        if all_d:
            k = max(int(len(all_d) * 0.05), 1)
            worst_at = sum(all_d[:k])

    ep_vals = sorted(v for v in endpoint_arrivals.values() if v > 0.0)
    if ep_vals:
        def _q(frac: float) -> float:
            idx = min(max(int(round(frac * (len(ep_vals) - 1))), 0), len(ep_vals) - 1)
            return float(ep_vals[idx])
        ep_quantiles = (_q(0.50), _q(0.75), _q(0.90), float(worst_at))
    else:
        ep_quantiles = (0.55 * worst_at, 0.75 * worst_at, 0.90 * worst_at, float(worst_at))

    return total_area, worst_at, ep_quantiles


def _find_dataset_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Locate all `(RTL_dir, Final_dir)` pairs under root (supports `dataset/` & `dataset_augment/`)."""
    pairs: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    # Direct match
    if (root / "RTL").is_dir() and (root / "Final").is_dir():
        pairs.append((root / "RTL", root / "Final"))
        seen.add(root.resolve())
    # Recursive discovery up to depth 3 (handles `circuitNetv3/dataset`, `circuitNetv3/dataset_augment`)
    for final_dir in sorted(root.rglob("Final")):
        if not final_dir.is_dir():
            continue
        parent = final_dir.parent.resolve()
        rtl_dir = final_dir.parent / "RTL"
        if rtl_dir.is_dir() and parent not in seen:
            pairs.append((rtl_dir, final_dir))
            seen.add(parent)
    return pairs


def _index_rtl_files(rtl_dir: Path) -> dict[str, tuple[Path, str]]:
    """Build lookup map from CircuitNet Final folder names to `(rtl_path, clock_port)`.

    Handles BOTH:
    - `<id>.<design_name>.<clk_port>.v` -> key `<id>_<design_name>` (CircuitNet 3.0)
    - `<design_name>.v` -> key `<design_name>` (standard flat layout)
    """
    index: dict[str, tuple[Path, str]] = {}
    for ext in ("*.v", "*.sv"):
        for p in rtl_dir.rglob(ext):
            stem = p.stem
            clk = "clk"
            index[stem] = (p, clk)
            parts = stem.split(".")
            if len(parts) >= 3:
                # CircuitNet 3.0 format: `<num_id>.<design_name>.<clk_port>.v`
                clk = parts[-1]
                canonical = f"{parts[0]}_{'.'.join(parts[1:-1])}"
                index[canonical] = (p, clk)
                index[canonical.replace(".", "_")] = (p, clk)
            elif len(parts) == 2:
                index[f"{parts[0]}_{parts[1]}"] = (p, clk)
    return index


def discover_circuitnet_samples(
    root_dir: str | Path,
    max_samples: Optional[int] = None,
    include_augmented: bool = True,
    deduplicate_rtl: bool = True,
) -> list[CircuitNetSample]:
    """Scan an extracted CircuitNet 3.0 directory and match RTL files with PPA labels.

    Builds a unified RTL index across BOTH `dataset/RTL` and `dataset_augment/RTL` (since
    CircuitNet 3.0 stores many base RTLs in `dataset_augment/RTL` while their `Final/`
    metrics live in `dataset/Final`), and matches `.e<k>` effort folders back to their base RTL.
    When `deduplicate_rtl=True` (default), keeps one clean canonical PPA sample per unique RTL
    (preferring `dataset/Final` over `dataset_augment/Final` and lowest `.e<k>` index) to prevent
    ambiguous multi-label noise on identical SOG inputs.
    """
    root = Path(root_dir)
    pairs = _find_dataset_pairs(root)
    if not pairs:
        raise FileNotFoundError(
            f"Expected 'RTL/' and 'Final/' directories under {root}. "
            "Extract SKLP-EDA-LAB/CircuitNet3.0 (circuitNetv3.zip) first."
        )

    # Build a UNIFIED RTL lookup index across all discovered RTL/ directories
    # (prefer non-augmented RTL paths when duplicates exist)
    pairs_ordered = sorted(pairs, key=lambda p: (1 if "augment" in str(p[1]).lower() else 0, str(p[1])))
    unified_rtl_index: dict[str, tuple[Path, str]] = {}
    for rtl_dir, _ in reversed(pairs_ordered):
        unified_rtl_index.update(_index_rtl_files(rtl_dir))

    scan_pairs = (
        pairs_ordered
        if include_augmented
        else [p for p in pairs_ordered if "augment" not in str(p[1]).lower()] or pairs_ordered
    )

    samples: list[CircuitNetSample] = []
    seen_ids: set[str] = set()
    seen_rtl_paths: set[str] = set()

    for _, final_dir in scan_pairs:
        is_aug_bucket = "augment" in str(final_dir).lower()

        for design_dir in sorted(final_dir.iterdir()):
            if not design_dir.is_dir():
                continue
            raw_name = design_dir.name
            base_lookup = re.sub(r"\.e[0-9]+$", "", raw_name, flags=re.IGNORECASE)
            match = unified_rtl_index.get(raw_name) or unified_rtl_index.get(base_lookup)
            if match is None:
                local_v = [p for p in design_dir.glob("*.v") if p.name != "final_netlist.v"]
                if not local_v:
                    continue
                rtl_path, clk_port = local_v[0], "clk"
            else:
                rtl_path, clk_port = match

            rtl_key = str(rtl_path.resolve())
            if deduplicate_rtl and rtl_key in seen_rtl_paths:
                continue

            design_id = f"aug_{raw_name}" if (is_aug_bucket and raw_name in seen_ids) else raw_name
            if design_id in seen_ids:
                continue

            feat_path = design_dir / "feature.json"
            pwr_path = design_dir / "power_summary.txt"
            netlist_path = design_dir / "final_netlist.v"

            meta: dict[str, Any] = {}
            if feat_path.is_file():
                try:
                    meta = json.loads(feat_path.read_text(encoding="utf-8", errors="ignore"))
                except json.JSONDecodeError:
                    meta = {}

            ep_quantiles: Optional[tuple[float, float, float, float]] = None
            if _is_per_instance_feature_json(meta):
                clock_ns = 5.0
                area, at, ep_quantiles = compute_post_route_metrics_from_circuitnet(
                    meta, netlist_path if netlist_path.is_file() else None
                )
                wns = clock_ns - at
                tns = min(wns, 0.0)
                power = 0.0
            else:
                clock_ns = _first_float(meta, ("clock_period", "clk_period", "clock_ns", "period"), default=5.0)
                area = _first_float(
                    meta,
                    ("area", "cell_area", "total_area", "design_area", "area_um2"),
                    default=0.0,
                )
                at = _first_float(
                    meta,
                    ("AT", "arrival_time", "max_arrival_time", "delay", "cpd"),
                    default=0.0,
                )
                wns = _first_float(
                    meta,
                    ("WNS", "wns", "worst_negative_slack", "slack"),
                    default=clock_ns - at,
                )
                tns = _first_float(meta, ("TNS", "tns", "total_negative_slack"), default=min(wns, 0.0))
                power = _first_float(
                    meta,
                    ("total_power_mw", "power_mw", "total_power", "power"),
                    default=0.0,
                )

            if pwr_path.is_file():
                parsed_pwr = parse_power_summary(pwr_path.read_text(encoding="utf-8", errors="ignore"))
                if parsed_pwr > 0.0:
                    power = parsed_pwr

            if area <= 0.0 or at <= 0.0 or power <= 0.0:
                continue

            seen_ids.add(design_id)
            seen_rtl_paths.add(rtl_key)
            samples.append(
                CircuitNetSample(
                    design_id=design_id,
                    source_group=infer_source_group(raw_name),
                    rtl_path=rtl_path,
                    feature_json_path=feat_path if feat_path.is_file() else None,
                    power_summary_path=pwr_path if pwr_path.is_file() else None,
                    area_um2=area,
                    arrival_time_ns=at,
                    wns_ns=wns,
                    tns_ns=tns,
                    total_power_mw=power,
                    clock_period_ns=clock_ns,
                    clock_port=clk_port,
                    endpoint_at_quantiles=ep_quantiles,
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                return samples

    return samples
