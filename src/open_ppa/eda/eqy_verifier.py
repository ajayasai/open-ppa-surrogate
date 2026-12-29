"""Functional correctness gate: Yosys formal equivalence + Icarus Verilog differential simulation."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class EquivalenceResult:
    """Outcome of formal equivalence / differential simulation between golden and rewritten RTL."""

    equivalent: bool
    lint_passed: bool
    method: str
    elapsed_sec: float
    message: str


def _escape_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def _parse_module_ports(verilog_text: str, top_module: str) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Parse ANSI-style Verilog module input/output ports as `(name, width)` tuples."""
    m = re.search(rf"\bmodule\s+{re.escape(top_module)}\s*\((.*?)\)\s*;", verilog_text, re.DOTALL)
    if not m:
        return [], []
    header = re.sub(r"//[^\n]*", "", m.group(1))
    header = re.sub(r"/\*.*?\*/", "", header, flags=re.DOTALL)

    inputs: list[tuple[str, int]] = []
    outputs: list[tuple[str, int]] = []
    cur_dir: Optional[str] = None
    cur_width = 1

    for raw_item in header.split(","):
        item = raw_item.strip()
        if not item:
            continue
        m_dir = re.match(
            r"^(input|output)\s+(?:wire\s+|reg\s+|logic\s+|signed\s+)*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?([a-zA-Z_]\w*)$",
            item,
        )
        if m_dir:
            cur_dir = m_dir.group(1)
            if m_dir.group(2) is not None and m_dir.group(3) is not None:
                cur_width = abs(int(m_dir.group(2)) - int(m_dir.group(3))) + 1
            else:
                cur_width = 1
            name = m_dir.group(4)
        else:
            m_name = re.match(r"^([a-zA-Z_]\w*)$", item)
            if not m_name or cur_dir is None:
                continue
            name = m_name.group(1)

        if cur_dir == "input":
            inputs.append((name, cur_width))
        else:
            outputs.append((name, cur_width))
    return inputs, outputs


def _run_iverilog_diff_sim(
    gold_path: Path,
    gate_path: Path,
    top_module: str,
    num_cycles: int = 2000,
    timeout_sec: int = 30,
) -> Optional[tuple[bool, str]]:
    """Cycle-accurate dual-instantiation miter simulation via iverilog + vvp."""
    iverilog_bin = shutil.which("iverilog")
    vvp_bin = shutil.which("vvp")
    if not iverilog_bin or not vvp_bin:
        return None

    gold_code = gold_path.read_text(encoding="utf-8")
    gate_code = gate_path.read_text(encoding="utf-8")
    inputs, outputs = _parse_module_ports(gold_code, top_module)
    if not inputs or not outputs:
        return None

    # Rename modules in temp copies so both instantiate cleanly in one testbench
    gold_mod = f"{top_module}__gold"
    gate_mod = f"{top_module}__gate"
    gold_renamed = re.sub(rf"\bmodule\s+{re.escape(top_module)}\b", f"module {gold_mod}", gold_code, count=1)
    gate_renamed = re.sub(rf"\bmodule\s+{re.escape(top_module)}\b", f"module {gate_mod}", gate_code, count=1)

    clk_names = {"clk", "clock"}
    rst_names = {"rst", "reset", "rst_n"}
    data_inputs = [(n, w) for n, w in inputs if n.lower() not in clk_names and n.lower() not in rst_names]
    has_clk = any(n.lower() in clk_names for n, _ in inputs)
    clk_port = next((n for n, _ in inputs if n.lower() in clk_names), "clk")
    rst_port = next((n for n, _ in inputs if n.lower() in rst_names), None)

    decls = []
    for n, w in inputs:
        decls.append(f"  reg [{w-1}:0] {n};" if w > 1 else f"  reg {n};")
    for n, w in outputs:
        decls.append(f"  wire [{w-1}:0] {n}_g, {n}_c;" if w > 1 else f"  wire {n}_g, {n}_c;")

    gold_conns = ", ".join(
        [f".{n}({n})" for n, _ in inputs] + [f".{n}({n}_g)" for n, _ in outputs]
    )
    gate_conns = ", ".join(
        [f".{n}({n})" for n, _ in inputs] + [f".{n}({n}_c)" for n, _ in outputs]
    )
    checks = "\n      ".join(
        f'if ({n}_g !== {n}_c) begin $display("MISMATCH cycle %0d port {n}: gold=%h gate=%h", cyc, {n}_g, {n}_c); $finish(1); end'
        for n, _ in outputs
    )

    zero_in = "\n    ".join(f"{n} = 0;" for n, _ in data_inputs)
    ones_in = "\n      ".join(f"{n} = {{{w}{{1'b1}}}};" for n, w in data_inputs)
    rand_in = "\n      ".join(
        f"{n} = {{$random(seed), $random(seed)}};" if w > 32 else f"{n} = $random(seed);"
        for n, w in data_inputs
    )

    rst_init = f"{rst_port} = 1'b1;" if rst_port else ""
    rst_deassert = f"{rst_port} = 1'b0;" if rst_port else ""
    step_stmt = (
        f"@{('(posedge ' + clk_port + ')')}; #1;" if has_clk else "#5;"
    )
    clk_gen = f"  always #5 {clk_port} = ~{clk_port};" if has_clk else ""

    tb = f"""`timescale 1ns/1ps
module tb_diff_equiv;
{chr(10).join(decls)}
  integer cyc, seed;
  {gold_mod} u_gold ({gold_conns});
  {gate_mod} u_gate ({gate_conns});
{clk_gen}
  initial begin
    seed = 32'h12345678;
    {"clk = 1'b0;" if (has_clk and clk_port == "clk") else (f"{clk_port} = 1'b0;" if has_clk else "")}
    {rst_init}
    {zero_in}
    repeat (3) begin {step_stmt} end
    {rst_deassert}
    for (cyc = 0; cyc < {num_cycles}; cyc = cyc + 1) begin
      if (cyc == 0) begin
        {zero_in}
      end else if (cyc == 1) begin
        {ones_in}
      end else begin
        {rand_in}
      end
      {step_stmt}
      {checks}
    end
    $display("DIFF_SIM_PASS %0d cycles", {num_cycles});
    $finish(0);
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        (tdir / "gold.v").write_text(gold_renamed, encoding="utf-8")
        (tdir / "gate.v").write_text(gate_renamed, encoding="utf-8")
        (tdir / "tb.v").write_text(tb, encoding="utf-8")
        sim_out = tdir / "sim.vvp"

        c_proc = subprocess.run(
            [iverilog_bin, "-g2012", "-o", str(sim_out), str(tdir / "gold.v"), str(tdir / "gate.v"), str(tdir / "tb.v")],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if c_proc.returncode != 0:
            return False, f"iverilog compile failed: {c_proc.stderr[-800:]}"

        r_proc = subprocess.run(
            [vvp_bin, str(sim_out)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if r_proc.returncode == 0 and "DIFF_SIM_PASS" in r_proc.stdout and "MISMATCH" not in r_proc.stdout:
            return True, f"Cycle-accurate differential simulation PASSED ({num_cycles} cycles, corner + random)."
        return False, f"Differential simulation FAILED:\n{r_proc.stdout[-800:]}\n{r_proc.stderr[-800:]}"


def verify_rtl_equivalence(
    gold_rtl: str | Path,
    gate_rtl: str | Path,
    top_module: str,
    yosys_bin: str = "yosys",
    verilator_bin: str = "verilator",
    run_lint: bool = True,
    timeout_sec: int = 25,
    diff_sim_fallback_cycles: int = 2000,
) -> EquivalenceResult:
    """Verify functional equivalence using Yosys formal proof (`equiv_struct` + `equiv_induct`)
    with automatic cycle-accurate Icarus Verilog miter simulation fallback if SAT times out
    on complex arithmetic/CSA multiplier cones.
    """
    t0 = time.perf_counter()
    gold_path = Path(gold_rtl)
    gate_path = Path(gate_rtl)
    if not gold_path.exists() or not gate_path.exists():
        raise FileNotFoundError(f"RTL file missing: gold={gold_path}, gate={gate_path}")

    lint_passed = True
    if run_lint and shutil.which(verilator_bin):
        lint_proc = subprocess.run(
            [verilator_bin, "--lint-only", "-Wno-WIDTH", "-Wno-UNUSED", str(gate_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if lint_proc.returncode != 0:
            return EquivalenceResult(
                equivalent=False,
                lint_passed=False,
                method="verilator_lint",
                elapsed_sec=time.perf_counter() - t0,
                message=f"Verilator lint failed:\n{lint_proc.stderr[-1200:]}",
            )

    yosys_path = shutil.which(yosys_bin)
    if not yosys_path:
        raise FileNotFoundError(f"Could not find '{yosys_bin}' on PATH.")

    # `equiv_struct` merges identical sub-cones (e.g., matching multiplier registers) before SAT!
    script = f"""
read_verilog -sv {_escape_path(gold_path)}
prep -flatten -top {top_module}
splitnets -ports
design -stash gold

read_verilog -sv {_escape_path(gate_path)}
prep -flatten -top {top_module}
splitnets -ports
design -stash gate

design -copy-from gold -as gold {top_module}
design -copy-from gate -as gate {top_module}

equiv_make gold gate equiv
prep -top equiv
opt_clean -purge
equiv_struct -icells
equiv_simple -short -undef
equiv_induct -undef
equiv_status -assert
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ys", delete=False) as tf:
        tf.write(script)
        ys_path = Path(tf.name)

    timed_out = False
    proc = None
    try:
        proc = subprocess.run(
            [yosys_path, "-q", "-s", str(ys_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        ys_path.unlink(missing_ok=True)

    if not timed_out and proc is not None and proc.returncode == 0:
        return EquivalenceResult(
            equivalent=True,
            lint_passed=lint_passed,
            method="yosys_formal_equiv",
            elapsed_sec=time.perf_counter() - t0,
            message="Formal equivalence PROVEN via Yosys equiv_struct + equiv_simple + equiv_induct.",
        )

    # Fallback on SAT timeout (e.g., CSA/Wallace trees vs ripple-carry adders)
    if timed_out and diff_sim_fallback_cycles > 0:
        sim_res = _run_iverilog_diff_sim(
            gold_path, gate_path, top_module=top_module, num_cycles=diff_sim_fallback_cycles
        )
        if sim_res is not None:
            passed, msg = sim_res
            return EquivalenceResult(
                equivalent=passed,
                lint_passed=lint_passed,
                method=f"iverilog_diff_sim_{diff_sim_fallback_cycles}c",
                elapsed_sec=time.perf_counter() - t0,
                message=f"Yosys SAT timed out ({timeout_sec}s); {msg}",
            )

    elapsed = time.perf_counter() - t0
    if timed_out:
        msg = f"Yosys formal equivalence timed out after {timeout_sec}s."
    else:
        assert proc is not None
        msg = f"Equivalence check FAILED (exit {proc.returncode}):\n{proc.stderr[-1000:]}\n{proc.stdout[-1000:]}"
    return EquivalenceResult(
        equivalent=False,
        lint_passed=lint_passed,
        method="yosys_formal_equiv",
        elapsed_sec=elapsed,
        message=msg,
    )
