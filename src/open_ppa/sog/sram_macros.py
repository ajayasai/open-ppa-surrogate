"""Analytical SRAM Macro PPA Estimator for large RISC-V/SoC cores (e.g., XiangShan Kunminghu-v3).

Detects blackboxed SRAM templates (`SRAMTemplate_*`, `sram_array_*`, `fakeram*`, `array_*x*`, etc.),
parses geometry `(depth, width, ports, banks)` from module names and/or Yosys parameters, and
estimates Area (um^2), Access Time (ns), and Total Power (mW) calibrated to 7nm FinFET (ASAP7/FakeRAM7)
or 45nm Planar CMOS (NanGate45/FakeRAM45).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional

_SRAM_NAME_RE = re.compile(
    r"(?:sramtemplate|sram_array|fakeram|syncspram|spram|dpram|sram_sp|sram_dp|sram_|_sram|rf_array|tag_array|data_array|array_\d+p)",
    re.IGNORECASE,
)
_DIM_RE = re.compile(r"(?:^|[^0-9])(\d+)\s*[xX]\s*(\d+)(?:[^0-9]|$)")
_PORTS_RE = re.compile(r"(2rw|1r1w|2r1w|1rw|sp|dp)", re.IGNORECASE)


@dataclass(frozen=True)
class SRAMGeometry:
    module_name: str
    depth: int
    width: int
    ports: str = "1rw"     # "1rw" (single-port) or "1r1w" / "2rw" (dual-port)
    banks: int = 1

    @property
    def total_bits(self) -> int:
        return self.depth * self.width * self.banks


@dataclass(frozen=True)
class SRAMMacroPPA:
    instance_name: str
    module_name: str
    pdk: str
    depth: int
    width: int
    ports: str
    total_bits: int
    area_um2: float
    access_time_ns: float
    total_power_mw: float
    dynamic_power_mw: float
    leakage_power_mw: float


# Calibrated technology parameters anchored to FakeRAM7 / 7nm HD 6T SRAM & FakeRAM45 / FreePDK45
_TECH_PARAMS: dict[str, dict[str, float]] = {
    "asap7": {
        "bitcell_um2": 0.027,       # 7nm FinFET 6T HD bitcell (~0.027 um^2)
        "periph_overhead": 0.42,    # Row/col decoders, sense amps, write drivers, control
        "base_access_ns": 0.14,     # Peripheral + sense-amp fixed floor (ns)
        "wl_bl_slope_ns": 0.042,    # Scales with log2(depth) + 0.5*log2(width)
        "energy_per_bit_pj": 0.018, # Dynamic access energy per active bit (pJ)
        "leakage_per_kbit_mw": 0.0012,
    },
    "nangate45": {
        "bitcell_um2": 0.48,        # 45nm planar 6T SRAM bitcell (~0.48 um^2)
        "periph_overhead": 0.48,
        "base_access_ns": 0.42,
        "wl_bl_slope_ns": 0.115,
        "energy_per_bit_pj": 0.14,
        "leakage_per_kbit_mw": 0.0045,
    },
    "sky130": {
        "bitcell_um2": 2.40,        # 130nm SkyWater 6T bitcell (OpenRAM sky130)
        "periph_overhead": 0.55,
        "base_access_ns": 1.35,
        "wl_bl_slope_ns": 0.30,
        "energy_per_bit_pj": 0.85,
        "leakage_per_kbit_mw": 0.0020,
    },
}


def is_sram_module(module_name: str, cell_params: Optional[dict[str, Any]] = None) -> bool:
    """Return True if a Verilog module name looks like a compiled SRAM macro or Kunminghu SRAMTemplate."""
    if _SRAM_NAME_RE.search(module_name):
        return True
    if cell_params:
        pkeys = {k.upper() for k in cell_params}
        if ("SETS" in pkeys or "DEPTH" in pkeys or "NUM_WORDS" in pkeys) and (
            "DATA_WIDTH" in pkeys or "WIDTH" in pkeys or "WORD_WIDTH" in pkeys
        ):
            return True
    return False


def _parse_yosys_param_int(val: Any) -> Optional[int]:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"[01]+", s) and len(s) >= 8:
            # Yosys JSON encodes integer parameters as 32-bit binary strings!
            return int(s, 2)
        try:
            return int(s, 0)
        except ValueError:
            return None
    return None


def parse_sram_geometry(
    module_name: str,
    cell_params: Optional[dict[str, Any]] = None,
    port_widths: Optional[dict[str, int]] = None,
) -> SRAMGeometry:
    """Infer `(depth, width, ports, banks)` from module naming, parameters, or port widths."""
    depth: Optional[int] = None
    width: Optional[int] = None
    banks = 1

    # 1. Explicit parameters (e.g. SETS=512, DATA_WIDTH=64, WAYS=4)
    if cell_params:
        up = {k.upper(): _parse_yosys_param_int(v) for k, v in cell_params.items()}
        for dk in ("DEPTH", "SETS", "NUM_WORDS", "ENTRIES", "N_SETS"):
            if up.get(dk):
                depth = up[dk]
                break
        for wk in ("DATA_WIDTH", "WIDTH", "WORD_WIDTH", "BIT_WIDTH", "DATA_BITS"):
            if up.get(wk):
                width = up[wk]
                break
        if up.get("WAYS") and up["WAYS"] > 1:
            banks = up["WAYS"]

    # 2. Naming pattern (e.g., `SRAMTemplate_512x256`, `fakeram7_256x64`, `array_1024x32_1r1w`)
    if depth is None or width is None:
        m = _DIM_RE.search(module_name)
        if m:
            d_cand, w_cand = int(m.group(1)), int(m.group(2))
            if depth is None:
                depth = d_cand
            if width is None:
                width = w_cand

    # 3. Port width fallback (`addr` width -> depth = 2^addr_w; `data` / `rdata` width -> width)
    if port_widths:
        if depth is None:
            for pname, pw in port_widths.items():
                if "addr" in pname.lower() and 2 <= pw <= 16:
                    depth = 1 << pw
                    break
        if width is None:
            for pname, pw in port_widths.items():
                if any(tok in pname.lower() for tok in ("rdata", "wdata", "dout", "din", "data")) and pw >= 4:
                    width = pw
                    break

    m_port = _PORTS_RE.search(module_name)
    ports = "1rw"
    if m_port:
        tok = m_port.group(1).lower()
        if tok in ("dp", "1r1w", "2rw", "2r1w"):
            ports = "1r1w" if tok == "dp" else tok
        else:
            ports = "1rw"

    return SRAMGeometry(
        module_name=module_name,
        depth=max(depth or 256, 16),
        width=max(width or 64, 4),
        ports=ports,
        banks=max(banks, 1),
    )


def estimate_sram_macro_ppa(
    instance_name: str,
    geometry: SRAMGeometry,
    pdk: str = "asap7",
    clock_period_ns: float = 0.5,
    activity_factor: float = 0.25,
) -> SRAMMacroPPA:
    """Estimate SRAM macro Area (um^2), Access Time (ns), and Power (mW) for target node."""
    tech = _TECH_PARAMS.get(pdk.lower(), _TECH_PARAMS["asap7"])
    port_area_mult = 1.0 if geometry.ports == "1rw" else (1.35 if geometry.ports == "1r1w" else 1.75)
    port_delay_mult = 1.0 if geometry.ports == "1rw" else 1.12
    port_pwr_mult = 1.0 if geometry.ports == "1rw" else 1.45

    bits = geometry.total_bits
    # Smaller arrays suffer higher relative peripheral overhead (~sqrt scaling); large arrays approach bitcell density
    periph_factor = 1.0 + tech["periph_overhead"] * (1.0 + 4.0 / math.sqrt(max(bits / 256.0, 1.0)))
    area_um2 = bits * tech["bitcell_um2"] * port_area_mult * periph_factor

    # Access time grows logarithmically with wordline/bitline RC capacitance
    log_d = math.log2(max(geometry.depth, 2))
    log_w = math.log2(max(geometry.width, 2))
    access_ns = (tech["base_access_ns"] + tech["wl_bl_slope_ns"] * (0.65 * log_d + 0.35 * log_w)) * port_delay_mult

    # Dynamic power: P = activity * energy_per_access * freq_ghz (pJ * GHz = mW)
    freq_ghz = 1.0 / max(clock_period_ns, 0.1)
    # Wordline + bitline + sense-amp energy scales with width * sqrt(depth / 64)
    access_energy_pj = (
        geometry.width
        * tech["energy_per_bit_pj"]
        * math.sqrt(max(geometry.depth / 64.0, 1.0))
        * geometry.banks
        * port_pwr_mult
    )
    dyn_mw = activity_factor * access_energy_pj * freq_ghz
    leak_mw = (bits / 1024.0) * tech["leakage_per_kbit_mw"] * port_area_mult

    return SRAMMacroPPA(
        instance_name=instance_name,
        module_name=geometry.module_name,
        pdk=pdk,
        depth=geometry.depth,
        width=geometry.width,
        ports=geometry.ports,
        total_bits=bits,
        area_um2=round(area_um2, 2),
        access_time_ns=round(access_ns, 4),
        total_power_mw=round(dyn_mw + leak_mw, 5),
        dynamic_power_mw=round(dyn_mw, 5),
        leakage_power_mw=round(leak_mw, 5),
    )
