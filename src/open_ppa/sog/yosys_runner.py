"""Run Yosys to convert RTL (.v/.sv) into a MasterRTL-style bit-level SOG JSON."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class YosysSOGResult:
    """Result metadata from running Yosys RTL -> SOG elaboration."""

    sog_json_path: Path
    top_module: Optional[str]
    elapsed_sec: float
    stdout: str
    stderr: str
    yosys_script: str


def _escape_yosys_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def rtl_to_sog_json(
    rtl_files: Iterable[str | Path],
    output_json: str | Path,
    top_module: Optional[str] = None,
    include_dirs: Optional[Iterable[str | Path]] = None,
    defines: Optional[dict[str, str]] = None,
    use_abc_sog: bool = True,
    yosys_bin: str = "yosys",
    timeout_sec: int = 120,
) -> YosysSOGResult:
    """Elaborate Verilog/SystemVerilog RTL into a bit-level Simple Operator Graph JSON.

    Follows the MasterRTL / RTL-Timer paradigm: transforms RTL into technology-independent
    single-bit operators ($_AND_, $_OR_, $_XOR_, $_NOT_, $_MUX_, $_DFF_*, etc.) without
    running slow standard-cell technology mapping or physical implementation.
    """
    resolved_bin = shutil.which(yosys_bin)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"Could not find '{yosys_bin}' on PATH. On Google Colab, run "
            "'bash scripts/colab_setup_eda.sh' and add oss-cad-suite/bin to PATH."
        )

    rtl_paths = [Path(p) for p in rtl_files]
    if not rtl_paths:
        raise ValueError("rtl_files must contain at least one Verilog/SystemVerilog file.")
    for p in rtl_paths:
        if not p.exists():
            raise FileNotFoundError(f"RTL file not found: {p}")

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inc_flags = ""
    if include_dirs:
        inc_flags = " ".join(f"-I{_escape_yosys_path(Path(d))}" for d in include_dirs)
    def_flags = ""
    if defines:
        def_flags = " ".join(
            f"-D{k}={v}" if v != "" else f"-D{k}" for k, v in defines.items()
        )

    lines: list[str] = []
    for p in rtl_paths:
        lines.append(f"read_verilog -sv {inc_flags} {def_flags} {_escape_yosys_path(p)}".strip())

    if top_module:
        lines.append(f"hierarchy -check -top {top_module}")
    else:
        lines.append("hierarchy -check -auto-top")

    lines.extend(
        [
            "proc",
            "flatten",
            "opt -fast",
            "memory -nomap",
            "opt -fast",
            "techmap",
            "opt -fast",
        ]
    )
    if use_abc_sog:
        # Light tech-independent bit-level normalization into simple operators
        lines.append("abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX")
    lines.extend(
        [
            "opt_clean -purge",
            f"write_json {_escape_yosys_path(out_path)}",
        ]
    )
    script_text = "\n".join(lines) + "\n"

    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ys", delete=False) as tf:
        tf.write(script_text)
        script_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [resolved_bin, "-q", "-s", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    finally:
        script_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(
            f"Yosys SOG extraction failed (exit {proc.returncode}).\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout[-1500:]}"
        )

    return YosysSOGResult(
        sog_json_path=out_path,
        top_module=top_module,
        elapsed_sec=elapsed,
        stdout=proc.stdout,
        stderr=proc.stderr,
        yosys_script=script_text,
    )
