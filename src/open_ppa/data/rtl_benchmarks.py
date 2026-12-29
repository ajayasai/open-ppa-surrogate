"""Parameterized synthesizable RTL benchmark generator for self-supervised PPA sweeps.

Generates diverse digital hardware microarchitectures across 6 distinct circuit families
(MAC pipelines, FIR filters, ALU units, Dot-Product trees, Barrel Shifters, CRC engines)
with controlled architectural knobs (bit-width, pipeline depth, reduction topology,
parallelism). Every generated module is clean Verilog-2001/SV, single-clock (`clk`),
and immediately synthesizable in Yosys + OpenROAD.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RTLDesignSpec:
    """Metadata and Verilog source for a generated benchmark RTL instance."""

    design_id: str
    source_group: str          # Family group for leak-free OOD / group-aware splitting
    top_module: str
    params: dict[str, Any]
    verilog_code: str
    default_clock_ns: float = 5.0

    def write(self, out_dir: str | Path) -> Path:
        out_path = Path(out_dir) / f"{self.design_id}.v"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.verilog_code, encoding="utf-8")
        return out_path


def make_mac_pipeline(width: int, pipe_stages: int, use_signed: bool = False) -> RTLDesignSpec:
    """Multiply-Accumulate (MAC) unit with configurable bit-width and 0..3 pipeline stages."""
    sign_kw = "signed " if use_signed else ""
    acc_w = 2 * width + 4
    mod = f"mac_w{width}_p{pipe_stages}_{'s' if use_signed else 'u'}"
    design_id = mod

    if pipe_stages <= 0:
        body = f"""
    wire {sign_kw}[{2*width-1}:0] prod = a * b;
    always @(posedge clk) begin
        if (rst) acc <= {acc_w}'d0;
        else if (en) acc <= acc + {{{{4{{prod[{2*width-1}]}}}}, prod}};
    end
""" if use_signed else f"""
    wire [{2*width-1}:0] prod = a * b;
    always @(posedge clk) begin
        if (rst) acc <= {acc_w}'d0;
        else if (en) acc <= acc + {{{{4'd0}}, prod}};
    end
"""
    elif pipe_stages == 1:
        ext = f"{{{{4{{prod_r[{2*width-1}]}}}}, prod_r}}" if use_signed else "{{4'd0}, prod_r}"
        body = f"""
    reg {sign_kw}[{2*width-1}:0] prod_r;
    reg en_r;
    always @(posedge clk) begin
        if (rst) begin
            prod_r <= {2*width}'d0;
            en_r <= 1'b0;
            acc <= {acc_w}'d0;
        end else begin
            prod_r <= a * b;
            en_r <= en;
            if (en_r) acc <= acc + {ext};
        end
    end
"""
    else:
        # 2+ stages: split operand registration + partial product split + accumulation
        half = max(width // 2, 2)
        hi = width - half
        body = f"""
    reg [{width-1}:0] a_r, b_r;
    reg en_r1, en_r2;
    reg [{2*half-1}:0] pp_ll;
    reg [{width-1}:0] pp_lh, pp_hl;
    reg [{2*hi-1}:0] pp_hh;
    wire [{2*width-1}:0] full_prod =
        ({{{{{2*width - 2*half}'d0}}, pp_ll}}) +
        ({{{{{width - half}'d0}}, pp_lh, {{{half}'d0}}}}) +
        ({{{{{width - half}'d0}}, pp_hl, {{{half}'d0}}}}) +
        ({{pp_hh, {{{2*half}'d0}}}});
    always @(posedge clk) begin
        if (rst) begin
            a_r <= 0; b_r <= 0; en_r1 <= 0; en_r2 <= 0;
            pp_ll <= 0; pp_lh <= 0; pp_hl <= 0; pp_hh <= 0;
            acc <= 0;
        end else begin
            a_r <= a; b_r <= b; en_r1 <= en;
            pp_ll <= a_r[{half-1}:0] * b_r[{half-1}:0];
            pp_lh <= a_r[{half-1}:0] * b_r[{width-1}:{half}];
            pp_hl <= a_r[{width-1}:{half}] * b_r[{half-1}:0];
            pp_hh <= a_r[{width-1}:{half}] * b_r[{width-1}:{half}];
            en_r2 <= en_r1;
            if (en_r2) acc <= acc + {{{{4'd0}}, full_prod}};
        end
    end
"""

    code = f"""module {mod} (
    input  wire clk,
    input  wire rst,
    input  wire en,
    input  wire {sign_kw}[{width-1}:0] a,
    input  wire {sign_kw}[{width-1}:0] b,
    output reg  {sign_kw}[{acc_w-1}:0] acc
);
{body}
endmodule
"""
    return RTLDesignSpec(
        design_id=design_id,
        source_group="mac_pipeline",
        top_module=mod,
        params={"width": width, "pipe_stages": pipe_stages, "signed": use_signed},
        verilog_code=code,
    )


def make_fir_filter(width: int, taps: int, transposed: bool = False) -> RTLDesignSpec:
    """Direct-form vs. transposed-form FIR filter (classic area vs. critical-path tradeoff)."""
    topo = "trans" if transposed else "direct"
    out_w = 2 * width + 4
    mod = f"fir_w{width}_t{taps}_{topo}"
    # Deterministic non-trivial integer tap coefficients
    coeffs = [((i * 7 + 3) % 15) + 1 for i in range(taps)]

    if not transposed:
        shift_regs = "\n".join(f"    reg [{width-1}:0] d{i};" for i in range(taps))
        shift_rst = "\n".join(f"            d{i} <= {width}'d0;" for i in range(taps))
        shift_upd = ["            d0 <= x_in;"] + [
            f"            d{i} <= d{i-1};" for i in range(1, taps)
        ]
        terms = " + ".join(f"(d{i} * {width}'d{coeffs[i]})" for i in range(taps))
        body = f"""
{shift_regs}
    wire [{out_w-1}:0] sum_comb = {terms};
    always @(posedge clk) begin
        if (rst) begin
{shift_rst}
            y_out <= {out_w}'d0;
        end else begin
{chr(10).join(shift_upd)}
            y_out <= sum_comb;
        end
    end
"""
    else:
        acc_regs = "\n".join(f"    reg [{out_w-1}:0] a{i};" for i in range(taps))
        acc_rst = "\n".join(f"            a{i} <= {out_w}'d0;" for i in range(taps))
        acc_upd = [f"            a0 <= x_in * {width}'d{coeffs[taps-1]};"] + [
            f"            a{i} <= a{i-1} + (x_in * {width}'d{coeffs[taps-1-i]});"
            for i in range(1, taps)
        ]
        body = f"""
{acc_regs}
    always @(posedge clk) begin
        if (rst) begin
{acc_rst}
        end else begin
{chr(10).join(acc_upd)}
        end
    end
    always @(*) y_out = a{taps-1};
"""

    code = f"""module {mod} (
    input  wire clk,
    input  wire rst,
    input  wire [{width-1}:0] x_in,
    output reg  [{out_w-1}:0] y_out
);
{body}
endmodule
"""
    return RTLDesignSpec(
        design_id=mod,
        source_group="fir_filter",
        top_module=mod,
        params={"width": width, "taps": taps, "transposed": transposed},
        verilog_code=code,
    )


def make_alu_unit(width: int, registered_io: bool = True, include_mul: bool = False) -> RTLDesignSpec:
    """Configurable integer ALU (bit-width, I/O registration, optional multiplier path)."""
    mod = f"alu_w{width}_{'reg' if registered_io else 'comb'}_{'mul' if include_mul else 'nomul'}"
    mul_branch = f"3'd7: res = a_i * b_i;" if include_mul else "3'd7: res = a_i ^ (~b_i);"

    if registered_io:
        body = f"""
    reg [{width-1}:0] a_i, b_i;
    reg [2:0] op_i;
    reg [{width-1}:0] res;
    always @(posedge clk) begin
        if (rst) begin
            a_i <= 0; b_i <= 0; op_i <= 0; y <= 0; zero <= 1'b1;
        end else begin
            a_i <= a; b_i <= b; op_i <= op;
            y <= res;
            zero <= (res == {width}'d0);
        end
    end
    always @(*) begin
        case (op_i)
            3'd0: res = a_i + b_i;
            3'd1: res = a_i - b_i;
            3'd2: res = a_i & b_i;
            3'd3: res = a_i | b_i;
            3'd4: res = a_i ^ b_i;
            3'd5: res = a_i << b_i[2:0];
            3'd6: res = a_i >> b_i[2:0];
            {mul_branch}
            default: res = {width}'d0;
        endcase
    end
"""
    else:
        body = f"""
    wire [{width-1}:0] a_i = a;
    wire [{width-1}:0] b_i = b;
    reg  [{width-1}:0] res;
    always @(*) begin
        case (op)
            3'd0: res = a_i + b_i;
            3'd1: res = a_i - b_i;
            3'd2: res = a_i & b_i;
            3'd3: res = a_i | b_i;
            3'd4: res = a_i ^ b_i;
            3'd5: res = a_i << b_i[2:0];
            3'd6: res = a_i >> b_i[2:0];
            {mul_branch}
            default: res = {width}'d0;
        endcase
        y = res;
        zero = (res == {width}'d0);
    end
"""
    code = f"""module {mod} (
    input  wire clk,
    input  wire rst,
    input  wire [2:0] op,
    input  wire [{width-1}:0] a,
    input  wire [{width-1}:0] b,
    output reg  [{width-1}:0] y,
    output reg  zero
);
{body}
endmodule
"""
    return RTLDesignSpec(
        design_id=mod,
        source_group="alu_unit",
        top_module=mod,
        params={"width": width, "registered_io": registered_io, "include_mul": include_mul},
        verilog_code=code,
    )


def make_dot_product(lanes: int, width: int, balanced_tree: bool = True) -> RTLDesignSpec:
    """Vector dot-product engine comparing linear adder chains vs. balanced binary trees."""
    topo = "tree" if balanced_tree else "chain"
    out_w = 2 * width + 4
    mod = f"dot_l{lanes}_w{width}_{topo}"

    a_ports = ",\n    ".join(f"input  wire [{width-1}:0] a{i}" for i in range(lanes))
    b_ports = ",\n    ".join(f"input  wire [{width-1}:0] b{i}" for i in range(lanes))
    prod_regs = "\n".join(f"    reg [{2*width-1}:0] p{i};" for i in range(lanes))
    prod_rst = "\n".join(f"            p{i} <= 0;" for i in range(lanes))
    prod_upd = "\n".join(f"            p{i} <= a{i} * b{i};" for i in range(lanes))

    if not balanced_tree:
        expr = " + ".join(f"p{i}" for i in range(lanes))
        red_lines = f"    wire [{out_w-1}:0] sum_w = {expr};"
    else:
        # Recursively pair terms into explicit balanced binary tree wires
        level_vars = [f"p{i}" for i in range(lanes)]
        red_stmts: list[str] = []
        lvl = 0
        while len(level_vars) > 1:
            next_vars = []
            for idx in range(0, len(level_vars), 2):
                if idx + 1 < len(level_vars):
                    wname = f"s_l{lvl}_{idx//2}"
                    red_stmts.append(
                        f"    wire [{out_w-1}:0] {wname} = {level_vars[idx]} + {level_vars[idx+1]};"
                    )
                    next_vars.append(wname)
                else:
                    next_vars.append(level_vars[idx])
            level_vars = next_vars
            lvl += 1
        red_stmts.append(f"    wire [{out_w-1}:0] sum_w = {level_vars[0]};")
        red_lines = "\n".join(red_stmts)

    code = f"""module {mod} (
    input  wire clk,
    input  wire rst,
    {a_ports},
    {b_ports},
    output reg  [{out_w-1}:0] y_out
);
{prod_regs}
{red_lines}
    always @(posedge clk) begin
        if (rst) begin
{prod_rst}
            y_out <= 0;
        end else begin
{prod_upd}
            y_out <= sum_w;
        end
    end
endmodule
"""
    return RTLDesignSpec(
        design_id=mod,
        source_group="dot_product_tree",
        top_module=mod,
        params={"lanes": lanes, "width": width, "balanced_tree": balanced_tree},
        verilog_code=code,
    )


def make_barrel_shifter(width: int, pipe_mid: bool = False) -> RTLDesignSpec:
    """Logarithmic barrel shifter with optional mid-stage pipeline register."""
    sh_bits = max((width - 1).bit_length(), 1)
    mod = f"bshift_w{width}_{'p1' if pipe_mid else 'p0'}"
    stages = []
    prev = "d_r"
    mid = sh_bits // 2
    decls = [f"    reg [{width-1}:0] d_r;", f"    reg [{sh_bits-1}:0] sh_r;"]
    mid_regs = ""
    mid_rst = ""
    mid_upd = ""

    for s in range(sh_bits):
        amt = 1 << s
        w = f"st{s}"
        decls.append(f"    wire [{width-1}:0] {w} = sh_r[{s}] ? {{{prev}[{width-1-amt}:0], {amt}'d0}} : {prev};")
        if pipe_mid and s == mid and mid > 0:
            mid_regs = f"    reg [{width-1}:0] mid_d;\n    reg [{sh_bits-1}:0] mid_sh;"
            mid_rst = "            mid_d <= 0; mid_sh <= 0;"
            mid_upd = f"            mid_d <= {w}; mid_sh <= sh_r;"
            # Replace subsequent stage references to sh_r with mid_sh
            prev = "mid_d"
        else:
            prev = w
        stages.append(s)

    if pipe_mid and mid > 0:
        # Update stage wires after mid to select using mid_sh
        fixed_decls = []
        for line in decls:
            if any(line.startswith(f"    wire [{width-1}:0] st{k} ") for k in range(mid + 1, sh_bits)):
                line = line.replace("sh_r[", "mid_sh[")
            fixed_decls.append(line)
        decls = fixed_decls

    code = f"""module {mod} (
    input  wire clk,
    input  wire rst,
    input  wire [{width-1}:0] d_in,
    input  wire [{sh_bits-1}:0] sh_amt,
    output reg  [{width-1}:0] d_out
);
{mid_regs}
{chr(10).join(decls)}
    always @(posedge clk) begin
        if (rst) begin
            d_r <= 0; sh_r <= 0;
{mid_rst}
            d_out <= 0;
        end else begin
            d_r <= d_in; sh_r <= sh_amt;
{mid_upd}
            d_out <= {prev};
        end
    end
endmodule
"""
    return RTLDesignSpec(
        design_id=mod,
        source_group="barrel_shifter",
        top_module=mod,
        params={"width": width, "pipe_mid": pipe_mid},
        verilog_code=code,
    )


def make_crc_engine(data_width: int, crc_width: int = 16) -> RTLDesignSpec:
    """Parallel XOR-tree CRC update step (XOR-dominated timing & power stress test)."""
    mod = f"crc_d{data_width}_c{crc_width}"
    poly = 0x1021 if crc_width == 16 else (0x04C11DB7 if crc_width == 32 else 0x07)
    code = f"""module {mod} (
    input  wire clk,
    input  wire rst,
    input  wire en,
    input  wire [{data_width-1}:0] data_in,
    output reg  [{crc_width-1}:0] crc_out
);
    integer i;
    reg [{crc_width-1}:0] next_crc;
    always @(*) begin
        next_crc = crc_out;
        for (i = {data_width-1}; i >= 0; i = i - 1) begin
            if (next_crc[{crc_width-1}] ^ data_in[i])
                next_crc = {{next_crc[{crc_width-2}:0], 1'b0}} ^ {crc_width}'h{poly:x};
            else
                next_crc = {{next_crc[{crc_width-2}:0], 1'b0}};
        end
    end
    always @(posedge clk) begin
        if (rst) crc_out <= {{{crc_width}{{1'b1}}}};
        else if (en) crc_out <= next_crc;
    end
endmodule
"""
    return RTLDesignSpec(
        design_id=mod,
        source_group="crc_engine",
        top_module=mod,
        params={"data_width": data_width, "crc_width": crc_width},
        verilog_code=code,
    )


def generate_benchmark_suite(compact: bool = False) -> list[RTLDesignSpec]:
    """Generate a curated suite of synthesizable RTL microarchitectures across 6 families.

    - `compact=True`: ~24 fast designs (great for quick Colab smoke test / 5-min sweep)
    - `compact=False`: ~80+ designs spanning 8..64 bits and multiple topologies
    """
    specs: list[RTLDesignSpec] = []

    mac_widths = [8, 12, 16] if compact else [6, 8, 10, 12, 16, 20, 24]
    for w in mac_widths:
        for p in (0, 1, 2):
            specs.append(make_mac_pipeline(w, p, use_signed=False))
            if not compact and p <= 1:
                specs.append(make_mac_pipeline(w, p, use_signed=True))

    fir_cfg = [(8, 4), (8, 8)] if compact else [(6, 4), (8, 4), (8, 6), (8, 8), (12, 4), (12, 6), (16, 4)]
    for w, t in fir_cfg:
        for tr in (False, True):
            specs.append(make_fir_filter(w, t, transposed=tr))

    alu_widths = [8, 16, 32] if compact else [8, 12, 16, 24, 32, 48, 64]
    for w in alu_widths:
        for reg_io in ([True] if compact else [False, True]):
            for mul in (False, True):
                if w > 32 and mul:
                    continue
                specs.append(make_alu_unit(w, registered_io=reg_io, include_mul=mul))

    dot_cfg = [(4, 8), (8, 8)] if compact else [(4, 6), (4, 8), (4, 12), (6, 8), (8, 8), (8, 12)]
    for lanes, w in dot_cfg:
        for bal in (False, True):
            specs.append(make_dot_product(lanes, w, balanced_tree=bal))

    sh_widths = [16, 32] if compact else [8, 16, 32, 64]
    for w in sh_widths:
        for pm in (False, True):
            specs.append(make_barrel_shifter(w, pipe_mid=pm))

    crc_cfg = [(8, 16), (16, 16)] if compact else [(4, 8), (8, 8), (8, 16), (16, 16), (8, 32), (16, 32), (32, 32)]
    for dw, cw in crc_cfg:
        specs.append(make_crc_engine(dw, cw))

    return specs
