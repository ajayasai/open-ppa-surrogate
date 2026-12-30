"""Ground-truth PPA oracle powered by Yosys tech-mapping + OpenROAD / OpenSTA."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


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


def _extract_top_level_liberty_items(lib_text: str) -> tuple[list[str], list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Parse a Liberty file's outer `library(...) { ... }` body into:
    - `attrs`: top-level scalar statements (`time_unit : "1ps";`, `capacitive_load_unit (1,ff);`)
    - `named_blocks`: top-level non-cell blocks `(kind, name, full_text)` (e.g., `lu_table_template`)
    - `cells`: `(cell_name, full_text)` pairs
    """
    m_lib = re.search(r"\blibrary\s*\([^)]*\)\s*\{", lib_text)
    if not m_lib:
        return [], [], []

    i = m_lib.end()
    n = len(lib_text)
    attrs: list[str] = []
    named_blocks: list[tuple[str, str, str]] = []
    cells: list[tuple[str, str]] = []

    while i < n:
        # Skip whitespace and comments
        while i < n:
            if lib_text[i].isspace():
                i += 1
            elif lib_text[i : i + 2] == "/*":
                end_c = lib_text.find("*/", i + 2)
                i = n if end_c == -1 else end_c + 2
            elif lib_text[i : i + 2] == "//":
                end_l = lib_text.find("\n", i + 2)
                i = n if end_l == -1 else end_l + 1
            else:
                break
        if i >= n or lib_text[i] == "}":
            break

        start = i
        # Scan until top-level `;` or `{` (respecting strings)
        in_str = False
        while i < n:
            ch = lib_text[i]
            if ch == '"':
                in_str = not in_str
                i += 1
            elif not in_str and ch == ";":
                stmt = lib_text[start : i + 1].strip()
                attrs.append(stmt)
                i += 1
                break
            elif not in_str and ch == "{":
                header = lib_text[start:i].strip()
                depth = 1
                i += 1
                while i < n and depth > 0:
                    c2 = lib_text[i]
                    if c2 == '"':
                        in_str = not in_str
                    elif not in_str:
                        if c2 == "{":
                            depth += 1
                        elif c2 == "}":
                            depth -= 1
                    i += 1
                block_text = lib_text[start:i].strip()
                m_hdr = re.match(r"^([A-Za-z_]\w*)\s*\(([^)]*)\)", header)
                if m_hdr:
                    kind = m_hdr.group(1)
                    bname = m_hdr.group(2).strip().strip('"')
                    if kind == "cell":
                        cells.append((bname, block_text))
                    else:
                        named_blocks.append((kind, bname, block_text))
                break
            else:
                i += 1

    return attrs, named_blocks, cells


def merge_liberty_files(lib_paths: Sequence[Path], output_path: Path) -> Path:
    """Merge split Liberty libraries (e.g., ASAP7 INVBUF + SIMPLE + AO + OA + SEQ) into a single
    clean `.lib` file so Yosys `abc` loads every cell via a single `-liberty` flag (bypassing
    Yosys's multi-liberty `.scl` merger bug that drops ASAP7 INVBUF cells).
    """
    if len(lib_paths) == 1:
        return lib_paths[0]

    area_semi_pat = re.compile(r"^(\s*area\s*:\s*[0-9eE.+\-]+)[ \t]*$", re.MULTILINE)
    merged_attrs: list[str] = []
    seen_attr_keys: set[str] = set()
    merged_blocks: list[str] = []
    seen_blocks: set[tuple[str, str]] = set()
    merged_cells: list[str] = []
    seen_cells: set[str] = set()

    for idx, p in enumerate(lib_paths):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        txt = area_semi_pat.sub(r"\1;", txt)
        attrs, blocks, cells = _extract_top_level_liberty_items(txt)

        for a in attrs:
            # Keep all top-level attributes from the primary library, and non-duplicate ones from others
            key = re.split(r"[:(]", a, maxsplit=1)[0].strip().lower()
            if idx == 0 or key not in seen_attr_keys:
                merged_attrs.append(a)
                seen_attr_keys.add(key)

        for kind, bname, btxt in blocks:
            bkey = (kind.lower(), bname)
            if bkey not in seen_blocks:
                merged_blocks.append(btxt)
                seen_blocks.add(bkey)

        for cname, ctxt in cells:
            if cname not in seen_cells:
                merged_cells.append(ctxt)
                seen_cells.add(cname)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(merged_attrs + merged_blocks + merged_cells)
    output_path.write_text(f"library (openppa_merged_lib) {{\n{body}\n}}\n", encoding="utf-8")
    return output_path


def detect_liberty_units(lib_path: Path) -> tuple[float, float]:
    """Detect `(time_unit_per_ns, default_load_in_lib_units)` from a Liberty `.lib` header.

    - NanGate45 / Sky130 (`time_unit : "1ns"`, cap in pF/fF) -> `(1.0, 0.01)`
    - ASAP7 7nm (`time_unit : "1ps"`, `capacitive_load_unit (1,ff)`) -> `(1000.0, 2.0)`
    """
    try:
        header = lib_path.read_text(encoding="utf-8", errors="ignore")[:8192]
    except OSError:
        return 1.0, 0.01

    time_per_ns = 1000.0 if re.search(r'time_unit\s*:\s*"1ps"', header, re.IGNORECASE) else 1.0
    is_ff = bool(re.search(r"capacitive_load_unit\s*\(\s*1\s*,\s*ff\s*\)", header, re.IGNORECASE))
    default_load = 2.0 if (is_ff and time_per_ns > 1.0) else (10.0 if is_ff else 0.01)
    return time_per_ns, default_load


def parse_opensta_reports(
    sta_stdout: str,
    clock_period_ns: float,
    time_unit_per_ns: float = 1.0,
) -> dict[str, Any]:
    """Parse OpenROAD / OpenSTA timing, power, and area outputs robustly into `(um^2, ns, mW)`.

    Handles both `1ns` libraries (NanGate45/Sky130) and `1ps` libraries (ASAP7 7nm).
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
    t_div = max(float(time_unit_per_ns), 1e-6)

    # Area: "Design area 1234 u^2 ..."
    m_area = re.search(r"Design area\s+([0-9eE.+\-]+)\s*(?:u\^2|um\^2)?", sta_stdout)
    if m_area:
        result["area_um2"] = float(m_area.group(1))

    # WNS / TNS: "wns max -0.42" or "wns -0.42"
    m_wns = re.search(r"^\s*wns(?:\s+max)?\s+([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)", sta_stdout, re.MULTILINE)
    if m_wns:
        result["wns_ns"] = float(m_wns.group(1)) / t_div

    m_tns = re.search(r"^\s*tns(?:\s+max)?\s+([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)", sta_stdout, re.MULTILINE)
    if m_tns:
        result["tns_ns"] = float(m_tns.group(1)) / t_div

    # Parse all reported path blocks (OpenSTA outputs one per Path Group alphabetically, so
    # `Path Group: asynchronous` reset-recovery can appear BEFORE `Path Group: core_clk`!).
    # Prefer synchronous path blocks (excluding `asynchronous` recovery/removal checks) and pick
    # the worst (maximum) data arrival time.
    path_blocks = re.findall(r"(Startpoint:.*?slack\s+\((?:MET|VIOLATED)\))", sta_stdout, re.DOTALL)
    sync_blocks = [
        b for b in path_blocks
        if not re.search(r"Path Group:\s*asynchronous\b", b, re.IGNORECASE)
        and not re.search(r"\((?:recovery|removal)\s+check\b", b, re.IGNORECASE)
    ]
    chosen_blocks = sync_blocks or path_blocks

    best_arr_ns: Optional[float] = None
    best_block = ""
    for blk in chosen_blocks:
        m_a = re.search(r"([+\-]?[0-9]+(?:\.[0-9]+)?)\s+data arrival time", blk)
        if m_a:
            val_ns = float(m_a.group(1)) / t_div
            if best_arr_ns is None or val_ns > best_arr_ns:
                best_arr_ns = val_ns
                best_block = blk.strip()[:2000]

    if best_arr_ns is not None:
        result["arrival_time_ns"] = best_arr_ns
        result["critical_path_text"] = best_block
    else:
        all_arr = [float(x) / t_div for x in re.findall(r"([+\-]?[0-9]+(?:\.[0-9]+)?)\s+data arrival time", sta_stdout)]
        if all_arr:
            result["arrival_time_ns"] = max(all_arr)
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

    if not result["critical_path_text"] and path_blocks:
        result["critical_path_text"] = path_blocks[0].strip()[:2000]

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
        include_dirs: Optional[Iterable[str | Path]] = None,
        defines: Optional[dict[str, str]] = None,
        use_slang: str = "auto",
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
            time_per_ns, default_load = detect_liberty_units(primary_lib)
            # When given split PDK libraries (e.g. ASAP7's 5 files), merge once into a single
            # unified `.lib` for Yosys/ABC to avoid Yosys's multi-liberty `.scl` merger bug.
            if len(self.liberty_files) > 1:
                merged_cache = primary_lib.parent / "_openppa_merged_for_yosys.lib"
                if not merged_cache.exists():
                    tmp_merge = primary_lib.parent / f"_openppa_merged_tmp_{os.getpid()}.lib"
                    merge_liberty_files(self.liberty_files, tmp_merge)
                    try:
                        tmp_merge.replace(merged_cache)
                    except OSError:
                        tmp_merge.unlink(missing_ok=True)
                ys_lib_flag = f"-liberty {_escape_path(merged_cache)}"
            else:
                ys_lib_flag = f"-liberty {_escape_path(primary_lib)}"
            abc_delay_ps = max(int(clock_period_ns * 1000.0), 100)

            from open_ppa.sog.yosys_runner import (
                _SLANG_HELP_CACHE,
                _build_read_commands,
                _resolve_slang_plugin,
                convert_sv_with_sv2v,
                sv2v_available,
            )

            has_sv = any(p.suffix.lower() == ".sv" for p in rtl_paths)
            slang_plugin = (
                _resolve_slang_plugin(self.yosys_bin)
                if (use_slang == "always" or (use_slang == "auto" and has_sv))
                else None
            )
            slang_help = _SLANG_HELP_CACHE.get(yosys_path, "")
            want_slang = (use_slang == "always") or (slang_plugin is not None)
            modes: list[str] = []
            if want_slang:
                modes.append("read_slang")
            if use_slang != "always":
                modes.append("read_verilog")
                if has_sv and sv2v_available():
                    modes.append("sv2v+read_verilog")

            ys_proc = None
            for mode in modes:
                cur_paths = rtl_paths
                sv2v_tmp: Optional[Path] = None
                if mode == "sv2v+read_verilog":
                    try:
                        sv2v_tmp = run_dir / f"_sv2v_{top_module}.v"
                        convert_sv_with_sv2v(rtl_paths, sv2v_tmp, include_dirs=include_dirs, defines=defines)
                        cur_paths = [sv2v_tmp]
                    except Exception:
                        continue

                try_slang = mode == "read_slang"
                cli_extra, read_lines = _build_read_commands(
                    rtl_paths=cur_paths,
                    top_module=top_module,
                    include_dirs=None if sv2v_tmp else include_dirs,
                    defines=defines,
                    use_slang=try_slang,
                    slang_plugin=slang_plugin or "builtin",
                    slang_help_text=slang_help if try_slang else "",
                )
                ys_lines = list(read_lines)
                ys_lines.extend(
                    [
                        f"hierarchy -top {top_module}" if try_slang else f"hierarchy -check -top {top_module}",
                        "proc; flatten; opt",
                        "fsm; opt; memory; opt",
                        "techmap; opt",
                        f"dfflibmap {ys_lib_flag}",
                        f"abc -D {abc_delay_ps} {ys_lib_flag}",
                        "opt_clean -purge",
                        f"stat {ys_lib_flag}",
                        f"write_verilog -noattr -noexpr {_escape_path(netlist_path)}",
                    ]
                )
                ys_path.write_text("\n".join(ys_lines) + "\n", encoding="utf-8")

                ys_proc = subprocess.run(
                    [yosys_path, "-q", *cli_extra, "-s", str(ys_path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                if ys_proc.returncode == 0 and netlist_path.exists():
                    break

            assert ys_proc is not None
            if ys_proc.returncode != 0 or not netlist_path.exists():
                raise RuntimeError(
                    f"Yosys tech-mapping failed for {design_id} (exit {ys_proc.returncode}):\n"
                    f"{ys_proc.stderr}\n{ys_proc.stdout[-1500:]}"
                )

            ys_area, cell_count = parse_yosys_stat(ys_proc.stdout)

            # Build OpenSTA / OpenROAD TCL script (read_lef first when available for OpenROAD OpenDB)
            # Clock period & I/O delays automatically scaled to Liberty time_unit (1ns vs 1ps for ASAP7!)
            clk_lib = clock_period_ns * time_per_ns
            io_del_lib = 0.1 * clk_lib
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
                    "set clk_ports {}",
                    f"foreach cname [list {{{clock_port}}} clk clock clk_i CLK CLOCK clk_in] {{",
                    "  set _p [get_ports -quiet $cname]",
                    "  if {[llength $_p] > 0} { set clk_ports $_p; break }",
                    "}",
                    "if {[llength $clk_ports] > 0} {",
                    f"  create_clock -name core_clk -period {clk_lib:.4f} $clk_ports",
                    "  set all_in [all_inputs]",
                    "  set non_clk_in [lsearch -all -inline -not -exact $all_in [lindex $clk_ports 0]]",
                    "  if {[llength $non_clk_in] > 0} {",
                    f"    set_input_delay -clock core_clk {io_del_lib:.4f} $non_clk_in",
                    "  }",
                    f"  set_output_delay -clock core_clk {io_del_lib:.4f} [all_outputs]",
                    "} else {",
                    f"  create_clock -name virt_clk -period {clk_lib:.4f}",
                    "  set_input_delay -clock virt_clk 0.0 [all_inputs]",
                    "  set_output_delay -clock virt_clk 0.0 [all_outputs]",
                    "}",
                    f"set_load {default_load:.4f} [all_outputs]",
                    "catch { report_checks -path_delay max -from [all_registers -clock_pins] -to [all_registers -data_pins] -fields {slew cap input_pins nets fanout} -digits 4 }",
                    "catch { report_checks -path_delay max -path_group core_clk -fields {slew cap input_pins nets fanout} -digits 4 }",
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

            parsed = parse_opensta_reports(
                sta_proc.stdout,
                clock_period_ns=clock_period_ns,
                time_unit_per_ns=time_per_ns,
            )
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
