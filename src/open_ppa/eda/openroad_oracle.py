"""Ground-truth PPA oracle powered by Yosys tech-mapping + OpenROAD / OpenSTA."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass
class PPALabel:
    """Measured physical/post-synthesis PPA metrics for one RTL design & clock target."""

    design_id: str
    top_module: str
    pdk: str
    clock_period_ns: float
    area_um2: float
    cell_count: int
    arrival_time_ns: float
    wns_ns: float
    tns_ns: float
    total_power_mw: float
    internal_power_mw: float = 0.0
    switching_power_mw: float = 0.0
    leakage_power_mw: float = 0.0
    critical_path_text: str = ""
    flow_stage: str = "opensta_post_synth"
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _escape_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def parse_yosys_stat(stat_text: str) -> tuple[float, int]:
    """Extract chip area (um^2) and total cell count from `yosys stat -liberty` output."""
    area = 0.0
    cells = 0

    m_area = re.search(r"Chip area for (?:top )?module[^\n:]*:\s*([0-9]+(?:\.[0-9]+)?)", stat_text)
    if m_area:
        area = float(m_area.group(1))

    m_cells = re.search(r"Number of cells:\s*([0-9]+)", stat_text)
    if m_cells:
        cells = int(m_cells.group(1))

    return area, cells


def parse_abc_delay_ns(yosys_stdout: str) -> float:
    """Extract post-mapping critical path delay (ns) from Yosys `abc -liberty` stdout."""
    # Example ABC line: "Delay =  1432.15 ps" or "Delay =    1.43 ns"
    matches = re.findall(r"Delay\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(ps|ns)?", yosys_stdout)
    if not matches:
        return 0.0
    val_str, unit = matches[-1]
    val = float(val_str)
    if (unit or "ps").lower() == "ps":
        return val / 1000.0
    return val


def parse_opensta_reports(sta_stdout: str, clock_period_ns: float) -> dict[str, Any]:
    """Parse OpenROAD / OpenSTA timing, power, and area outputs robustly.

    Handles both `openroad -exit` and standalone `sta` formatting variations.
    """
    result: dict[str, Any] = {
        "area_um2": 0.0,
        "wns_ns": 0.0,
        "tns_ns": 0.0,
        "arrival_time_ns": 0.0,
        "internal_power_mw": 0.0,
        "switching_power_mw": 0.0,
        "leakage_power_mw": 0.0,
        "total_power_mw": 0.0,
        "critical_path_text": "",
    }

    # Area: "Design area 1234 u^2 ..."
    m_area = re.search(r"Design area\s+([0-9eE.+\-]+)\s*(?:u\^2|um\^2)?", sta_stdout)
    if m_area:
        result["area_um2"] = float(m_area.group(1))

    # WNS / TNS: "wns max -0.42" or "wns -0.42"
    m_wns = re.search(r"^\s*wns(?:\s+max)?\s+([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)", sta_stdout, re.MULTILINE)
    if m_wns:
        result["wns_ns"] = float(m_wns.group(1))

    m_tns = re.search(r"^\s*tns(?:\s+max)?\s+([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)", sta_stdout, re.MULTILINE)
    if m_tns:
        result["tns_ns"] = float(m_tns.group(1))

    # Worst arrival time from report_checks: "   1.83   data arrival time"
    m_arr = re.search(r"([+\-]?[0-9]+(?:\.[0-9]+)?)\s+data arrival time", sta_stdout)
    if m_arr:
        result["arrival_time_ns"] = float(m_arr.group(1))
    else:
        # Derive arrival time from clock period - wns when direct line absent
        result["arrival_time_ns"] = max(clock_period_ns - result["wns_ns"], 0.0)

    # Power table Total row (OpenSTA prints Watts by default -> convert W -> mW):
    # Example: "Total                  1.23e-04   2.34e-04   5.67e-06   3.63e-04 100.0%"
    m_pwr = re.search(
        r"^\s*Total\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)",
        sta_stdout,
        re.MULTILINE,
    )
    if m_pwr:
        # Heuristic unit detection: OpenSTA reports Watts (typically < 1.0 for blocks);
        # convert to mW (* 1e3). If report explicitly mentions mW, keep as-is.
        scale = 1.0 if re.search(r"Power\s*\(\s*mW\s*\)", sta_stdout, re.IGNORECASE) else 1000.0
        result["internal_power_mw"] = float(m_pwr.group(1)) * scale
        result["switching_power_mw"] = float(m_pwr.group(2)) * scale
        result["leakage_power_mw"] = float(m_pwr.group(3)) * scale
        result["total_power_mw"] = float(m_pwr.group(4)) * scale

    # Extract concise critical path snippet for Gemini bottleneck prompts
    m_path = re.search(r"(Startpoint:.*?slack\s+\((?:MET|VIOLATED)\))", sta_stdout, re.DOTALL)
    if m_path:
        result["critical_path_text"] = m_path.group(1).strip()[:2000]

    return result


class OpenROADOracle:
    """Runs Yosys tech-mapping + OpenROAD/OpenSTA to collect real PPA labels."""

    def __init__(
        self,
        liberty_files: Iterable[str | Path],
        pdk_name: str = "nangate45",
        lef_files: Optional[Iterable[str | Path]] = None,
        yosys_bin: str = "yosys",
        openroad_bin: str = "openroad",
        sta_bin: str = "sta",
        allow_abc_fallback: bool = True,
    ) -> None:
        self.liberty_files = [Path(p) for p in liberty_files]
        if not self.liberty_files:
            raise ValueError("Provide at least one standard-cell .lib file.")
        if lef_files is not None:
            self.lef_files = [Path(p) for p in lef_files]
        else:
            # Auto-discover tech + macro LEFs next to the primary Liberty file (tech.lef FIRST!)
            pdk_dir = self.liberty_files[0].parent
            found = sorted(pdk_dir.glob("*.lef")) if pdk_dir.is_dir() else []
            self.lef_files = sorted(found, key=lambda p: (0 if "tech" in p.name.lower() else 1, p.name))
        self.pdk_name = pdk_name
        self.yosys_bin = yosys_bin
        self.openroad_bin = openroad_bin
        self.sta_bin = sta_bin
        self.allow_abc_fallback = allow_abc_fallback

    def _resolve_sta_engine(self) -> Optional[tuple[str, list[str]]]:
        or_path = shutil.which(self.openroad_bin)
        if or_path:
            return "openroad", [or_path, "-exit", "-no_init"]
        sta_path = shutil.which(self.sta_bin)
        if sta_path:
            return "sta", [sta_path, "-exit"]
        return None

    def evaluate(
        self,
        rtl_files: Iterable[str | Path],
        top_module: str,
        design_id: str,
        clock_period_ns: float = 5.0,
        clock_port: str = "clk",
        work_dir: Optional[str | Path] = None,
        timeout_sec: int = 180,
    ) -> PPALabel:
        """Synthesize RTL to standard cells and measure Area, Timing (AT/WNS/TNS), and Power."""
        yosys_path = shutil.which(self.yosys_bin)
        if not yosys_path:
            raise FileNotFoundError(f"Could not find '{self.yosys_bin}' on PATH.")
        for lib in self.liberty_files:
            if not lib.exists():
                raise FileNotFoundError(f"Liberty file not found: {lib}")

        rtl_paths = [Path(p) for p in rtl_files]
        t0 = time.perf_counter()

        tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
        run_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        try:
            netlist_path = run_dir / f"{top_module}_synth.v"
            ys_path = run_dir / "synth.ys"
            sta_tcl_path = run_dir / "sta.tcl"

            primary_lib = self.liberty_files[0]
            lib_flags = " ".join(f"-liberty {_escape_path(lb)}" for lb in self.liberty_files)
            abc_delay_ps = max(int(clock_period_ns * 1000.0), 100)

            ys_lines = [f"read_verilog -sv {_escape_path(p)}" for p in rtl_paths]
            ys_lines.extend(
                [
                    f"hierarchy -check -top {top_module}",
                    "proc; flatten; opt",
                    "fsm; opt; memory; opt",
                    "techmap; opt",
                    f"dfflibmap {lib_flags}",
                    f"abc -D {abc_delay_ps} -liberty {_escape_path(primary_lib)}",
                    "opt_clean -purge",
                    f"stat {lib_flags}",
                    f"write_verilog -noattr -noexpr {_escape_path(netlist_path)}",
                ]
            )
            ys_path.write_text("\n".join(ys_lines) + "\n", encoding="utf-8")

            ys_proc = subprocess.run(
                [yosys_path, "-q", "-s", str(ys_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if ys_proc.returncode != 0 or not netlist_path.exists():
                raise RuntimeError(
                    f"Yosys tech-mapping failed for {design_id} (exit {ys_proc.returncode}):\n"
                    f"{ys_proc.stderr}\n{ys_proc.stdout[-1500:]}"
                )

            ys_area, cell_count = parse_yosys_stat(ys_proc.stdout)

            # Build OpenSTA / OpenROAD TCL script (read_lef first when available for OpenROAD OpenDB)
            tcl_lines: list[str] = []
            for lef in self.lef_files:
                if lef.exists():
                    tcl_lines.append(f"read_lef {_escape_path(lef)}")
            for lb in self.liberty_files:
                tcl_lines.append(f"read_liberty {_escape_path(lb)}")
            tcl_lines.extend(
                [
                    f"read_verilog {_escape_path(netlist_path)}",
                    f"link_design {top_module}",
                    f"set clk_ports [get_ports -quiet {{{clock_port}}}]",
                    "if {[llength $clk_ports] > 0} {",
                    f"  create_clock -name core_clk -period {clock_period_ns:.4f} $clk_ports",
                    "  set all_in [all_inputs]",
                    "  set non_clk_in [lsearch -all -inline -not -exact $all_in [lindex $clk_ports 0]]",
                    "  if {[llength $non_clk_in] > 0} {",
                    f"    set_input_delay -clock core_clk {0.1 * clock_period_ns:.4f} $non_clk_in",
                    "  }",
                    f"  set_output_delay -clock core_clk {0.1 * clock_period_ns:.4f} [all_outputs]",
                    "} else {",
                    f"  create_clock -name virt_clk -period {clock_period_ns:.4f}",
                    "  set_input_delay -clock virt_clk 0.0 [all_inputs]",
                    "  set_output_delay -clock virt_clk 0.0 [all_outputs]",
                    "}",
                    "set_load 0.01 [all_outputs]",
                    "report_checks -path_delay max -fields {slew cap input_pins nets fanout} -digits 4",
                    "report_wns -max -digits 4",
                    "report_tns -max -digits 4",
                    "report_power -digits 6",
                    "report_design_area",
                    "exit",
                ]
            )
            sta_tcl_path.write_text("\n".join(tcl_lines) + "\n", encoding="utf-8")

            def _build_abc_fallback() -> PPALabel:
                abc_delay = parse_abc_delay_ns(ys_proc.stdout)
                wns_proxy = clock_period_ns - abc_delay
                freq_ghz = 1.0 / max(clock_period_ns, 0.1)
                pwr_proxy = max(ys_area * 0.00045 * freq_ghz, 1e-4)
                return PPALabel(
                    design_id=design_id,
                    top_module=top_module,
                    pdk=self.pdk_name,
                    clock_period_ns=clock_period_ns,
                    area_um2=ys_area,
                    cell_count=cell_count,
                    arrival_time_ns=abc_delay,
                    wns_ns=wns_proxy,
                    tns_ns=min(wns_proxy, 0.0),
                    total_power_mw=pwr_proxy,
                    flow_stage="yosys_abc_mapped_fallback",
                    elapsed_sec=time.perf_counter() - t0,
                )

            engine_info = self._resolve_sta_engine()
            if engine_info is None:
                return _build_abc_fallback()

            engine_name, cmd_prefix = engine_info
            sta_proc = subprocess.run(
                cmd_prefix + [str(sta_tcl_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if sta_proc.returncode != 0:
                if self.allow_abc_fallback:
                    return _build_abc_fallback()
                raise RuntimeError(
                    f"{engine_name} STA failed for {design_id} (exit {sta_proc.returncode}):\n"
                    f"{sta_proc.stderr}\n{sta_proc.stdout[-1500:]}"
                )

            parsed = parse_opensta_reports(sta_proc.stdout, clock_period_ns=clock_period_ns)
            final_area = parsed["area_um2"] if parsed["area_um2"] > 0 else ys_area
            elapsed = time.perf_counter() - t0

            return PPALabel(
                design_id=design_id,
                top_module=top_module,
                pdk=self.pdk_name,
                clock_period_ns=clock_period_ns,
                area_um2=final_area,
                cell_count=cell_count,
                arrival_time_ns=parsed["arrival_time_ns"],
                wns_ns=parsed["wns_ns"],
                tns_ns=parsed["tns_ns"],
                total_power_mw=parsed["total_power_mw"],
                internal_power_mw=parsed["internal_power_mw"],
                switching_power_mw=parsed["switching_power_mw"],
                leakage_power_mw=parsed["leakage_power_mw"],
                critical_path_text=parsed["critical_path_text"],
                flow_stage=f"{engine_name}_post_synth",
                elapsed_sec=elapsed,
            )
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
