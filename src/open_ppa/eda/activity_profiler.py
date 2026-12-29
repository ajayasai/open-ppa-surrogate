"""Fast 100-cycle dynamic switching-activity (VCD toggle rate) profiler via Icarus Verilog."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .eqy_verifier import _parse_module_ports


@dataclass
class ActivityProfile:
    """Measured dynamic switching statistics from fast RTL simulation."""

    mean_toggle_per_cycle: float
    total_bit_toggles: int
    total_tracked_bits: int
    cycles_simulated: int


def parse_vcd_toggle_rate(vcd_text: str, cycles: int) -> ActivityProfile:
    """Parse an IEEE-1364 VCD dump and compute bit-level toggle rate per clock cycle."""
    bit_widths: dict[str, int] = {}
    last_val: dict[str, str] = {}
    toggles = 0
    in_dump = False

    for raw in vcd_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("$var "):
            parts = line.split()
            if len(parts) >= 5:
                try:
                    width = int(parts[2])
                    sym = parts[3]
                    bit_widths[sym] = width
                except ValueError:
                    pass
        elif line.startswith("$enddefinitions"):
            in_dump = True
        elif in_dump:
            if line.startswith("#") or line.startswith("$"):
                continue
            if line[0] in "01xzXZ":
                val, sym = line[0], line[1:]
                prev = last_val.get(sym)
                if prev is not None and prev != val and val in "01" and prev in "01":
                    toggles += 1
                last_val[sym] = val
            elif line[0] in "bB":
                parts = line[1:].split()
                if len(parts) == 2:
                    bits, sym = parts[0], parts[1]
                    prev = last_val.get(sym)
                    if prev is not None:
                        w = max(len(bits), len(prev))
                        b1 = bits.zfill(w)
                        b0 = prev.zfill(w)
                        toggles += sum(
                            1 for c0, c1 in zip(b0, b1) if c0 != c1 and c0 in "01" and c1 in "01"
                        )
                    last_val[sym] = bits

    total_bits = max(sum(bit_widths.values()), 1)
    c_eff = max(cycles, 1)
    return ActivityProfile(
        mean_toggle_per_cycle=toggles / float(total_bits * c_eff),
        total_bit_toggles=toggles,
        total_tracked_bits=total_bits,
        cycles_simulated=c_eff,
    )


def profile_rtl_activity(
    rtl_path: str | Path,
    top_module: str,
    num_cycles: int = 100,
    timeout_sec: int = 20,
) -> Optional[ActivityProfile]:
    """Run a fast randomized 100-cycle VCD simulation with `iverilog` + `vvp` to measure toggle rate."""
    iverilog_bin = shutil.which("iverilog")
    vvp_bin = shutil.which("vvp")
    if not iverilog_bin or not vvp_bin:
        return None

    src = Path(rtl_path).read_text(encoding="utf-8")
    inputs, outputs = _parse_module_ports(src, top_module)
    if not inputs:
        return None

    clk_names = {"clk", "clock"}
    rst_names = {"rst", "reset", "rst_n"}
    clk_port = next((n for n, _ in inputs if n.lower() in clk_names), None)
    rst_port = next((n for n, _ in inputs if n.lower() in rst_names), None)
    data_inputs = [(n, w) for n, w in inputs if n != clk_port and n != rst_port]

    decls = [f"  reg [{w-1}:0] {n};" if w > 1 else f"  reg {n};" for n, w in inputs]
    decls += [f"  wire [{w-1}:0] {n};" if w > 1 else f"  wire {n};" for n, w in outputs]
    conns = ", ".join(f".{n}({n})" for n, _ in inputs + outputs)
    rand_in = "\n      ".join(
        f"{n} = {{$random(seed), $random(seed)}};" if w > 32 else f"{n} = $random(seed);"
        for n, w in data_inputs
    )
    zero_in = "\n    ".join(f"{n} = 0;" for n, _ in data_inputs)

    clk_gen = f"  always #5 {clk_port} = ~{clk_port};" if clk_port else ""
    clk_init = f"{clk_port} = 0;" if clk_port else ""
    rst_init = f"{rst_port} = 1;" if rst_port else ""
    rst_off = f"{rst_port} = 0;" if rst_port else ""
    step = f"@(posedge {clk_port}); #1;" if clk_port else "#10;"

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        vcd_path = tdir / "act.vcd"
        tb = f"""`timescale 1ns/1ps
module tb_activity;
{chr(10).join(decls)}
  integer cyc, seed;
  {top_module} dut ({conns});
{clk_gen}
  initial begin
    seed = 32'hCAFEBABE;
    {clk_init}
    {rst_init}
    {zero_in}
    repeat (3) begin {step} end
    {rst_off}
    $dumpfile("{str(vcd_path).replace(chr(92), '/')}");
    $dumpvars(0, dut);
    for (cyc = 0; cyc < {num_cycles}; cyc = cyc + 1) begin
      {rand_in}
      {step}
    end
    $finish(0);
  end
endmodule
"""
        (tdir / "tb.v").write_text(tb, encoding="utf-8")
        sim_bin = tdir / "sim.vvp"
        c_proc = subprocess.run(
            [iverilog_bin, "-g2012", "-o", str(sim_bin), str(Path(rtl_path).resolve()), str(tdir / "tb.v")],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if c_proc.returncode != 0:
            return None
        r_proc = subprocess.run(
            [vvp_bin, str(sim_bin)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if r_proc.returncode != 0 or not vcd_path.exists():
            return None
        return parse_vcd_toggle_rate(vcd_path.read_text(encoding="utf-8", errors="ignore"), cycles=num_cycles)
