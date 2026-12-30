"""Live Colab Verification for Large Hierarchical SystemVerilog RISC-V Cores (Kunminghu-v3 ready):

Tests ALL 3 large-core upgrades live on ASAP7 (7nm FinFET) using our 45nm->7nm fine-tuned surrogate
and validates every unique logic block against ground-truth OpenROAD 26Q4 + OpenSTA:
1. `yosys-slang` (`read_slang`) IEEE 1800-2017 SystemVerilog parsing
2. Analytical 7nm SRAM macro PPA modeling (`SRAMTemplate_*`)
3. Hierarchical auto-partitioning, repeated-instance memoization & core-level PPA roll-up

Evaluates TWO multi-module SystemVerilog RISC-V targets:
- Target A: `KMHv3_CoreSlice.sv` — modern SystemVerilog (`always_ff`, `always_comb`, `typedef struct packed`,
  `logic`, generate loops) mirroring XiangShan Kunminghu-v3's OoO + Vector (`YunSuan`) + 320 Kb `SRAMTemplate_*`
  hierarchy (12 logic instances across 6 unique modules + 4 SRAM macros).
- Target B: Real open-source **RISC-V 32I (`riscv_top`)** multi-module CPU core fetched directly from
  `The-OpenROAD-Project/OpenROAD-flow-scripts/flow/designs/src/riscv32i` (official ORFS ASAP7 reference core)!
"""

from __future__ import annotations

import json
import pickle
import re
import time
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np

from open_ppa.data import group_train_val_test_split
from open_ppa.dse.explorer import EnsembleSurrogate
from open_ppa.eda import OpenROADOracle
from open_ppa.eda.openroad_oracle import merge_liberty_files
from open_ppa.models import TabularPPASurrogate
from open_ppa.models.gnn_surrogate import GNNPPASurrogate
from open_ppa.sog import predict_hierarchical_ppa, yosys_slang_available

# Modern IEEE 1800-2017 SystemVerilog core slice mirroring XiangShan Kunminghu-v3 hierarchy:
# Decode + Rename/Issue Age-Matrix + 4x 64-bit IntAlu + 2x Mul + 4x YunSuan Vector Lanes + LSU CAM + 4x SRAMTemplate
KMHV3_SLICE_SV = """// Kunminghu-v3-style SystemVerilog OoO + Vector + SRAM Core Slice
typedef struct packed {
    logic [5:0]  op;
    logic [4:0]  rs1;
    logic [4:0]  rs2;
    logic [4:0]  rd;
    logic [31:0] imm;
    logic        is_vec;
    logic        is_mem;
} kmh_uop_t;

// Blackbox SRAMTemplate macros following OpenXiangShan naming conventions
(* blackbox *)
module SRAMTemplate_ICache_512x256_1rw (
    input  logic         clock,
    input  logic         ren,
    input  logic         wen,
    input  logic [8:0]   addr,
    input  logic [255:0] wdata,
    output logic [255:0] rdata
);
endmodule

(* blackbox *)
module SRAMTemplate_DCache_512x256_1r1w (
    input  logic         clock,
    input  logic         ren,
    input  logic         wen,
    input  logic [8:0]   raddr,
    input  logic [8:0]   waddr,
    input  logic [255:0] wdata,
    output logic [255:0] rdata
);
endmodule

(* blackbox *)
module SRAMTemplate_TAGE_1024x32_1r1w (
    input  logic        clock,
    input  logic        ren,
    input  logic        wen,
    input  logic [9:0]  raddr,
    input  logic [9:0]  waddr,
    input  logic [31:0] wdata,
    output logic [31:0] rdata
);
endmodule

(* blackbox *)
module SRAMTemplate_ROB_256x128_1r1w (
    input  logic         clock,
    input  logic         ren,
    input  logic         wen,
    input  logic [7:0]   raddr,
    input  logic [7:0]   waddr,
    input  logic [127:0] wdata,
    output logic [127:0] rdata
);
endmodule

module KMHv3_DecodeUnit (
    input  logic        clk,
    input  logic        rst,
    input  logic [31:0] inst_in,
    output logic [55:0] uop_bits
);
    kmh_uop_t u;
    always_comb begin
        u.op     = inst_in[6:1];
        u.rd     = inst_in[11:7];
        u.rs1    = inst_in[19:15];
        u.rs2    = inst_in[24:20];
        u.is_vec = (inst_in[6:0] == 7'b1010111);
        u.is_mem = (inst_in[6:0] == 7'b0000011) || (inst_in[6:0] == 7'b0100011);
        unique case (inst_in[6:0])
            7'b0010011: u.imm = {{20{inst_in[31]}}, inst_in[31:20]};
            7'b0100011: u.imm = {{20{inst_in[31]}}, inst_in[31:25], inst_in[11:7]};
            7'b1100011: u.imm = {{19{inst_in[31]}}, inst_in[31], inst_in[7], inst_in[30:25], inst_in[11:8], 1'b0};
            7'b0110111: u.imm = {inst_in[31:12], 12'd0};
            default:    u.imm = {inst_in[31:12], inst_in[11:0]};
        endcase
    end
    always_ff @(posedge clk) begin
        if (rst) uop_bits <= 56'd0;
        else     uop_bits <= {u.op, u.rs1, u.rs2, u.rd, u.imm, u.is_vec, u.is_mem};
    end
endmodule

module KMHv3_IssueQueueArbiter (
    input  logic        clk,
    input  logic        rst,
    input  logic [15:0] ready_vec,
    input  logic [15:0] age_prio,
    input  logic [6:0]  wb_tag,
    input  logic [6:0]  entry_tag0,
    input  logic [6:0]  entry_tag1,
    input  logic [6:0]  entry_tag2,
    input  logic [6:0]  entry_tag3,
    output logic [3:0]  grant_idx,
    output logic        grant_valid,
    output logic [3:0]  wakeup_hits
);
    logic [15:0] cand;
    logic [3:0]  sel;
    logic        vld;
    always_comb begin
        cand = ready_vec & (age_prio | ~age_prio);
        sel = 4'd0;
        vld = 1'b0;
        for (int i = 15; i >= 0; i--) begin
            if (cand[i]) begin
                sel = i[3:0];
                vld = 1'b1;
            end
        end
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            grant_idx   <= 4'd0;
            grant_valid <= 1'b0;
            wakeup_hits <= 4'd0;
        end else begin
            grant_idx   <= sel;
            grant_valid <= vld;
            wakeup_hits <= {
                (wb_tag == entry_tag3),
                (wb_tag == entry_tag2),
                (wb_tag == entry_tag1),
                (wb_tag == entry_tag0)
            };
        end
    end
endmodule

module KMHv3_IntAlu64 (
    input  logic        clk,
    input  logic        rst,
    input  logic [2:0]  func,
    input  logic [63:0] src1,
    input  logic [63:0] src2,
    output logic [63:0] res,
    output logic        cmp_eq
);
    logic [63:0] a_r, b_r, out_c;
    logic [2:0]  f_r;
    always_comb begin
        unique case (f_r)
            3'd0: out_c = a_r + b_r;
            3'd1: out_c = a_r - b_r;
            3'd2: out_c = a_r & b_r;
            3'd3: out_c = a_r | b_r;
            3'd4: out_c = a_r ^ b_r;
            3'd5: out_c = a_r << b_r[5:0];
            3'd6: out_c = a_r >> b_r[5:0];
            3'd7: out_c = (a_r < b_r) ? 64'd1 : 64'd0;
        endcase
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            a_r <= '0; b_r <= '0; f_r <= '0; res <= '0; cmp_eq <= 1'b0;
        end else begin
            a_r <= src1; b_r <= src2; f_r <= func;
            res <= out_c;
            cmp_eq <= (a_r == b_r);
        end
    end
endmodule

module KMHv3_IntMul16 (
    input  logic        clk,
    input  logic        rst,
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [31:0] prod
);
    logic [15:0] a_r, b_r;
    logic [15:0] pp_ll, pp_lh, pp_hl, pp_hh;
    logic [31:0] sum_w;
    assign sum_w = {16'd0, pp_ll} + {8'd0, pp_lh, 8'd0} + {8'd0, pp_hl, 8'd0} + {pp_hh, 16'd0};
    always_ff @(posedge clk) begin
        if (rst) begin
            a_r <= '0; b_r <= '0; pp_ll <= '0; pp_lh <= '0; pp_hl <= '0; pp_hh <= '0; prod <= '0;
        end else begin
            a_r <= a; b_r <= b;
            pp_ll <= a_r[7:0]  * b_r[7:0];
            pp_lh <= a_r[7:0]  * b_r[15:8];
            pp_hl <= a_r[15:8] * b_r[7:0];
            pp_hh <= a_r[15:8] * b_r[15:8];
            prod  <= sum_w;
        end
    end
endmodule

module KMHv3_YunSuan_VecLane (
    input  logic        clk,
    input  logic        rst,
    input  logic [1:0]  vop,
    input  logic [31:0] vs1,
    input  logic [31:0] vs2,
    input  logic [31:0] vd_in,
    output logic [31:0] vd_out
);
    logic [15:0] p0, p1;
    logic [31:0] vd_r, alu_w;
    logic [1:0]  op_r;
    always_comb begin
        unique case (op_r)
            2'd0: alu_w = vd_r + {16'd0, p0} + {16'd0, p1};
            2'd1: alu_w = {p1, p0} ^ vd_r;
            2'd2: alu_w = {p1 + vd_r[31:16], p0 + vd_r[15:0]};
            2'd3: alu_w = (p0 > p1) ? {16'd0, p0} : {16'd0, p1};
        endcase
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            p0 <= '0; p1 <= '0; vd_r <= '0; op_r <= '0; vd_out <= '0;
        end else begin
            p0     <= vs1[7:0]  * vs2[7:0];
            p1     <= vs1[15:8] * vs2[15:8];
            vd_r   <= vd_in;
            op_r   <= vop;
            vd_out <= alu_w;
        end
    end
endmodule

module KMHv3_LsuAddrCam (
    input  logic        clk,
    input  logic        rst,
    input  logic [39:0] load_paddr,
    input  logic [39:0] sq_addr0,
    input  logic [39:0] sq_addr1,
    input  logic [39:0] sq_addr2,
    input  logic [39:0] sq_addr3,
    input  logic [3:0]  sq_valid,
    output logic [3:0]  fwd_mask,
    output logic        fwd_hit
);
    logic [3:0] hit_c;
    assign hit_c[0] = sq_valid[0] && (load_paddr[39:3] == sq_addr0[39:3]);
    assign hit_c[1] = sq_valid[1] && (load_paddr[39:3] == sq_addr1[39:3]);
    assign hit_c[2] = sq_valid[2] && (load_paddr[39:3] == sq_addr2[39:3]);
    assign hit_c[3] = sq_valid[3] && (load_paddr[39:3] == sq_addr3[39:3]);
    always_ff @(posedge clk) begin
        if (rst) begin
            fwd_mask <= 4'd0;
            fwd_hit  <= 1'b0;
        end else begin
            fwd_mask <= hit_c;
            fwd_hit  <= |hit_c;
        end
    end
endmodule

module KMHv3_CoreSlice (
    input  logic         clk,
    input  logic         rst,
    input  logic [31:0]  fetch_inst,
    input  logic [63:0]  op_a,
    input  logic [63:0]  op_b,
    input  logic [15:0]  iq_ready,
    input  logic [8:0]   cache_idx,
    output logic [63:0]  wb_res,
    output logic [31:0]  vec_res,
    output logic         lsu_hit
);
    logic [55:0]  uop_w;
    logic [3:0]   g_idx, w_hits, fwd_m;
    logic         g_vld;
    logic [63:0]  alu_out [0:3];
    logic [3:0]   alu_eq;
    logic [31:0]  mul_out [0:1];
    logic [31:0]  vec_out [0:3];
    logic [255:0] ic_rdata, dc_rdata;
    logic [31:0]  tage_rdata;
    logic [127:0] rob_rdata;

    // 4x XiangShan SRAMTemplate Macros (320 Kbits total)
    SRAMTemplate_ICache_512x256_1rw u_icache (
        .clock(clk), .ren(1'b1), .wen(1'b0), .addr(cache_idx), .wdata(256'd0), .rdata(ic_rdata)
    );
    SRAMTemplate_DCache_512x256_1r1w u_dcache (
        .clock(clk), .ren(1'b1), .wen(g_vld), .raddr(cache_idx), .waddr(cache_idx), .wdata({4{op_a}}), .rdata(dc_rdata)
    );
    SRAMTemplate_TAGE_1024x32_1r1w u_tage (
        .clock(clk), .ren(1'b1), .wen(1'b0), .raddr({1'b0, cache_idx}), .waddr(10'd0), .wdata(32'd0), .rdata(tage_rdata)
    );
    SRAMTemplate_ROB_256x128_1r1w u_rob (
        .clock(clk), .ren(1'b1), .wen(g_vld), .raddr(cache_idx[7:0]), .waddr(cache_idx[7:0]), .wdata({op_a, op_b}), .rdata(rob_rdata)
    );

    // Frontend Decode + Backend Issue Queue
    KMHv3_DecodeUnit u_decode (.clk(clk), .rst(rst), .inst_in(fetch_inst ^ ic_rdata[31:0]), .uop_bits(uop_w));
    KMHv3_IssueQueueArbiter u_iq (
        .clk(clk), .rst(rst), .ready_vec(iq_ready), .age_prio(tage_rdata[15:0]),
        .wb_tag(uop_w[6:0]), .entry_tag0(rob_rdata[6:0]), .entry_tag1(rob_rdata[13:7]),
        .entry_tag2(rob_rdata[20:14]), .entry_tag3(rob_rdata[27:21]),
        .grant_idx(g_idx), .grant_valid(g_vld), .wakeup_hits(w_hits)
    );

    // 4x 64-bit Integer ALU Cluster
    genvar gi;
    generate
        for (gi = 0; gi < 4; gi++) begin : gen_alu
            KMHv3_IntAlu64 u_alu (
                .clk(clk), .rst(rst), .func(uop_w[2:0] ^ gi[2:0]),
                .src1(op_a ^ dc_rdata[gi*64 +: 64]), .src2(op_b),
                .res(alu_out[gi]), .cmp_eq(alu_eq[gi])
            );
        end
    endgenerate

    // 2x Pipelined Integer Multipliers
    generate
        for (gi = 0; gi < 2; gi++) begin : gen_mul
            KMHv3_IntMul16 u_mul (
                .clk(clk), .rst(rst), .a(op_a[gi*16 +: 16]), .b(op_b[gi*16 +: 16]), .prod(mul_out[gi])
            );
        end
    endgenerate

    // 4x YunSuan Vector Execution Lanes
    generate
        for (gi = 0; gi < 4; gi++) begin : gen_vec
            KMHv3_YunSuan_VecLane u_vlane (
                .clk(clk), .rst(rst), .vop(uop_w[1:0]),
                .vs1(ic_rdata[gi*32 +: 32]), .vs2(dc_rdata[gi*32 +: 32]),
                .vd_in(rob_rdata[gi*32 +: 32]), .vd_out(vec_out[gi])
            );
        end
    endgenerate

    // Load-Store Forwarding Address CAM
    KMHv3_LsuAddrCam u_lsu_cam (
        .clk(clk), .rst(rst), .load_paddr(op_a[39:0]),
        .sq_addr0(dc_rdata[39:0]), .sq_addr1(dc_rdata[79:40]),
        .sq_addr2(dc_rdata[119:80]), .sq_addr3(dc_rdata[159:120]),
        .sq_valid(w_hits), .fwd_mask(fwd_m), .fwd_hit(lsu_hit)
    );

    assign wb_res  = alu_out[0] ^ alu_out[1] ^ alu_out[2] ^ alu_out[3] ^ {mul_out[1], mul_out[0]};
    assign vec_res = vec_out[0] ^ vec_out[1] ^ vec_out[2] ^ vec_out[3];
endmodule
"""


def _ordered_asap7_libs(asap7_dir: Path) -> list[Path]:
    libs = sorted(p for p in asap7_dir.glob("*.lib") if not p.name.startswith("_openppa_"))
    priority = ("INVBUF", "SIMPLE", "AO", "OA", "SEQ")
    def _rank(p: Path) -> tuple[int, str]:
        up = p.name.upper()
        for i, key in enumerate(priority):
            if f"_{key}_" in up:
                return (i, p.name)
        return (len(priority), p.name)
    return sorted(libs, key=_rank)


def _fetch_real_riscv_core(dest_dir: Path) -> tuple[list[Path], str, str]:
    """Fetch real open-source multi-module RISC-V 32I CPU core from ORFS (`flow/designs/src/riscv32i`).

    Returns `(verilog_files, top_module, clock_port)`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    api_url = "https://api.github.com/repos/The-OpenROAD-Project/OpenROAD-flow-scripts/contents/flow/designs/src/riscv32i"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "open-ppa-surrogate"})
        items = json.loads(urllib.request.urlopen(req, timeout=20).read())
    except Exception as exc:
        print(f"Could not list ORFS riscv32i directory: {exc}", flush=True)
        return [], "riscv_top", "clk"

    files: list[Path] = []
    for item in items:
        name = item.get("name", "")
        dl = item.get("download_url")
        if not dl or item.get("type") != "file":
            continue
        low = name.lower()
        if "_tb" in low or "testbench" in low:
            continue
        if name.endswith((".v", ".sv", ".vh", ".svh")):
            out = dest_dir / name
            if not out.exists():
                urllib.request.urlretrieve(dl, out)
            if name.endswith((".v", ".sv")):
                files.append(out)

    files = sorted(files)
    # Detect top module name and clock port automatically from fetched sources
    top_mod = "riscv_top"
    clk_port = "clk"
    mod_names: list[str] = []
    for fp in files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_]*)\s*[#(;]", txt):
            mod_names.append(m.group(1))
        if "module riscv_top" in txt or "riscv_top" in fp.stem.lower() or fp.name == "top.v":
            for cand in ("clk", "clock", "clk_i"):
                if re.search(rf"\b{cand}\b", txt):
                    clk_port = cand
                    break
    if "riscv_top" not in mod_names and mod_names:
        top_candidates = [m for m in mod_names if "top" in m.lower()]
        top_mod = top_candidates[0] if top_candidates else mod_names[0]
    print(f"Fetched ORFS riscv32i: {len(files)} files, modules={mod_names}, top={top_mod}, clk={clk_port}", flush=True)
    return files, top_mod, clk_port


def main() -> None:
    drive_root = Path("/content/drive/MyDrive/OpenPPA_Workspace")
    ckpt_dir = drive_root / "checkpoints"
    asap7_dir = Path("/content/eda_tools/pdk/asap7")

    asap7_libs = _ordered_asap7_libs(asap7_dir)
    asap7_lefs = sorted(asap7_dir.glob("*.lef"), key=lambda p: (0 if "tech" in p.name.lower() else 1, p.name))
    merged_lib = asap7_dir / "_openppa_merged_for_yosys.lib"
    if not merged_lib.exists():
        merge_liberty_files(asap7_libs, merged_lib)

    slang_ok = yosys_slang_available()
    print(f"yosys-slang (`read_slang`) available: {slang_ok}", flush=True)

    # Load our 45nm -> 7nm FinFET Fine-Tuned Stacked Surrogate (LightGBM + FT BiGNN)
    with (drive_root / "sog_cache" / "dataset_asap7_7nm_openroad.pkl").open("rb") as f:
        asap7_samples = pickle.load(f)
    tr, va, _ = group_train_val_test_split(asap7_samples, train_frac=0.70, val_frac=0.15, seed=42)
    m_lgb = TabularPPASurrogate(backend="lightgbm", n_ensemble=5, seed=42).fit(tr)
    m_ft = GNNPPASurrogate.load(ckpt_dir / "ft_asap7_7nm_gnn.pt")
    surrogate_7nm = EnsembleSurrogate([m_lgb, m_ft]).fit_weights(va)

    oracle_7nm = OpenROADOracle(liberty_files=asap7_libs, lef_files=asap7_lefs, pdk_name="asap7")

    # =========================================================================
    # TARGET A: Kunminghu-v3-Style SystemVerilog OoO + Vector + SRAM Core Slice
    # =========================================================================
    work_a = Path("/content/tmp_kmhv3_bench")
    work_a.mkdir(exist_ok=True)
    sv_path = work_a / "KMHv3_CoreSlice.sv"
    sv_path.write_text(KMHV3_SLICE_SV, encoding="utf-8")

    t0 = time.perf_counter()
    kmh_report = predict_hierarchical_ppa(
        rtl_files=[sv_path],
        surrogate=surrogate_7nm,
        top_module="KMHv3_CoreSlice",
        pdk="asap7",
        clock_period_ns=0.5,
        max_nodes_per_block=25000,
        use_slang="auto",
        work_dir=work_a / "hier",
    )
    kmh_pred_sec = time.perf_counter() - t0
    print(
        f"\n[Target A: KMHv3_CoreSlice] Predicted in {kmh_pred_sec:.2f}s (frontend={kmh_report.frontend_used}) | "
        f"Total Area={kmh_report.total_area_um2:.1f} um2 (Logic={kmh_report.logic_area_um2:.1f}, SRAM={kmh_report.sram_area_um2:.1f} [{kmh_report.total_sram_kbits} Kb]) | "
        f"Est Core AT={kmh_report.estimated_core_arrival_ns:.4f} ns ({kmh_report.estimated_fmax_ghz:.2f} GHz) | "
        f"Power={kmh_report.total_power_mw:.3f} mW",
        flush=True,
    )

    # Validate EVERY unique KMHv3 logic block against Ground-Truth OpenROAD 26Q4 ASAP7 7nm!
    # Use a plain-Verilog/SV copy without blackbox SRAM top wrapper for clean Yosys block synthesis
    kmh_block_validation = []
    true_logic_area_total = 0.0
    true_logic_pwr_total = 0.0
    true_worst_block_at = 0.0
    t_or = time.perf_counter()
    for blk in kmh_report.logic_blocks:
        sub_files = [sv_path]
        if slang_ok:
            sub_v = work_a / f"{blk.module_name}_flat.v"
            import subprocess
            p_sl = subprocess.run(
                [
                    "yosys", "-q", "-m", "slang", "-p",
                    f"read_slang --top {blk.module_name} -DSYNTHESIS {sv_path}; proc; opt; write_verilog -noattr {sub_v}",
                ],
                capture_output=True, text=True, check=False,
            )
            if p_sl.returncode == 0 and sub_v.exists():
                sub_files = [sub_v]

        lbl = oracle_7nm.evaluate(
            sub_files,
            top_module=blk.module_name,
            design_id=f"kmh_{blk.module_name}",
            clock_period_ns=0.5,
            work_dir=work_a / f"eda_{blk.module_name}",
        )
        true_logic_area_total += lbl.area_um2 * blk.instance_count
        true_logic_pwr_total += lbl.total_power_mw * blk.instance_count
        true_worst_block_at = max(true_worst_block_at, lbl.arrival_time_ns)
        kmh_block_validation.append(
            {
                "module": blk.module_name,
                "count": blk.instance_count,
                "sog_nodes": blk.sog_nodes,
                "pred_area_1x": blk.per_inst_area_um2,
                "true_area_1x": round(lbl.area_um2, 2),
                "area_err_pct": round(abs(blk.per_inst_area_um2 - lbl.area_um2) / max(lbl.area_um2, 1e-3) * 100.0, 1),
                "pred_at_ns": blk.pred_arrival_ns,
                "true_at_ns": round(lbl.arrival_time_ns, 4),
                "at_err_pct": round(abs(blk.pred_arrival_ns - lbl.arrival_time_ns) / max(lbl.arrival_time_ns, 1e-3) * 100.0, 1),
                "pred_pwr_1x_mw": blk.per_inst_power_mw,
                "true_pwr_1x_mw": round(lbl.total_power_mw, 5),
                "flow_stage": lbl.flow_stage,
            }
        )
    kmh_or_sec = time.perf_counter() - t_or

    # =========================================================================
    # TARGET B: Real Open-Source Multi-Module RISC-V Core (ORFS `riscv32i`)
    # =========================================================================
    rv_dir = Path("/content/tmp_riscv32i_src")
    rv_files, rv_top, rv_clk = _fetch_real_riscv_core(rv_dir)
    riscv_result = {"status": "skipped", "files_fetched": len(rv_files)}
    if rv_files:
        try:
            # 1) Full `riscv_top` hierarchy (verifies automatic detection & 7nm modeling of real upstream `fakeram7_256x32` SRAM macros!)
            t_top = time.perf_counter()
            rv_top_report = predict_hierarchical_ppa(
                rtl_files=rv_files,
                surrogate=surrogate_7nm,
                top_module=rv_top,
                pdk="asap7",
                clock_period_ns=1.0,
                max_nodes_per_block=25000,
                include_dirs=[rv_dir],
                use_slang="auto",
                work_dir=Path("/content/tmp_riscv32i_top_hier"),
            )
            rv_top_sec = time.perf_counter() - t_top

            # 2) Pure CPU Core (`riscv`: controller + datapath + 32x32 regfile + ALU + shifter + comparator)
            #    Validated end-to-end against ground-truth OpenROAD 26Q4 + OpenSTA on ASAP7 7nm!
            core_mod = "riscv"
            t_rv = time.perf_counter()
            rv_report = predict_hierarchical_ppa(
                rtl_files=rv_files,
                surrogate=surrogate_7nm,
                top_module=core_mod,
                pdk="asap7",
                clock_period_ns=1.0,
                max_nodes_per_block=25000,
                include_dirs=[rv_dir],
                use_slang="auto",
                work_dir=Path("/content/tmp_riscv32i_core_hier"),
            )
            rv_pred_sec = time.perf_counter() - t_rv

            t_rv_or = time.perf_counter()
            rv_lbl = oracle_7nm.evaluate(
                rv_files,
                top_module=core_mod,
                design_id="orfs_riscv32i_core_asap7",
                clock_period_ns=1.0,
                clock_port=rv_clk,
                work_dir=Path("/content/tmp_riscv32i_eda"),
            )
            rv_or_sec = time.perf_counter() - t_rv_or
            # Also print the riscv.v header and critical path for transparency
            rv_v_file = rv_dir / "riscv.v"
            if rv_v_file.exists():
                print("[Target B riscv.v header]:", rv_v_file.read_text(errors="ignore")[:300].replace("\n", " "), flush=True)
            print("[Target B OpenSTA critical path]:\n" + (rv_lbl.critical_path_text or "(none)")[:900], flush=True)
            riscv_result = {
                "status": "ok",
                "core_name": f"ORFS riscv32i ({core_mod} core inside {rv_top})",
                "files_fetched": len(rv_files),
                "frontend_used": rv_report.frontend_used,
                "pred_sec": round(rv_pred_sec, 2),
                "openroad_sec": round(rv_or_sec, 2),
                "unique_logic_modules": rv_report.unique_logic_modules,
                "total_logic_instances": rv_report.total_logic_instances,
                "pred_logic_area_um2": rv_report.logic_area_um2,
                "true_openroad_area_um2": round(rv_lbl.area_um2, 2),
                "area_err_pct": round(abs(rv_report.logic_area_um2 - rv_lbl.area_um2) / max(rv_lbl.area_um2, 1e-3) * 100.0, 1),
                "pred_worst_block_at_ns": rv_report.worst_block_arrival_ns,
                "pred_core_at_ns": rv_report.estimated_core_arrival_ns,
                "true_openroad_at_ns": round(rv_lbl.arrival_time_ns, 4),
                "at_err_pct": round(abs(rv_report.estimated_core_arrival_ns - rv_lbl.arrival_time_ns) / max(rv_lbl.arrival_time_ns, 1e-3) * 100.0, 1),
                "pred_power_mw": rv_report.total_power_mw,
                "true_openroad_power_mw": round(rv_lbl.total_power_mw, 5),
                "power_err_pct": round(abs(rv_report.total_power_mw - rv_lbl.total_power_mw) / max(rv_lbl.total_power_mw, 1e-5) * 100.0, 1),
                "critical_block": rv_report.critical_block,
                "flow_stage": rv_lbl.flow_stage,
                "top_blocks": [
                    {
                        "module": b.module_name,
                        "count": b.instance_count,
                        "nodes": b.sog_nodes,
                        "area": b.total_area_um2,
                        "at_ns": b.pred_arrival_ns,
                        "pwr_mw": b.total_power_mw,
                    }
                    for b in rv_report.logic_blocks[:10]
                ],
                "full_soc_top_summary": {
                    "top_module": rv_top_report.top_module,
                    "pred_sec": round(rv_top_sec, 2),
                    "total_area_um2": rv_top_report.total_area_um2,
                    "logic_area_um2": rv_top_report.logic_area_um2,
                    "sram_area_um2": rv_top_report.sram_area_um2,
                    "total_sram_macros": rv_top_report.total_sram_macros,
                    "total_sram_kbits": rv_top_report.total_sram_kbits,
                    "sram_macros": [
                        {"inst": m.instance_name, "mod": m.module_name, "kbits": round(m.total_bits / 1024.0, 1), "area_um2": m.area_um2, "access_ns": m.access_time_ns, "pwr_mw": m.total_power_mw}
                        for m in rv_top_report.sram_macros
                    ],
                },
            }
            print(
                f"\n[Target B: ORFS riscv32i ({core_mod})] Pred={rv_pred_sec:.2f}s vs OpenROAD={rv_or_sec:.2f}s | "
                f"Area {rv_report.logic_area_um2:.1f} vs {rv_lbl.area_um2:.1f} um2 ({riscv_result['area_err_pct']}%) | "
                f"AT {rv_report.estimated_core_arrival_ns:.4f} vs {rv_lbl.arrival_time_ns:.4f} ns ({riscv_result['at_err_pct']}%) | "
                f"Pwr {rv_report.total_power_mw:.4f} vs {rv_lbl.total_power_mw:.4f} mW ({riscv_result['power_err_pct']}%) | "
                f"Top-SoC SRAM macros detected: {rv_top_report.total_sram_macros} ({rv_top_report.total_sram_kbits} Kb)",
                flush=True,
            )
        except Exception as exc:
            import traceback
            riscv_result = {"status": f"error: {exc}", "traceback": traceback.format_exc()[-1000:], "files_fetched": len(rv_files)}

    summary = {
        "yosys_slang_available": slang_ok,
        "kmhv3_core_slice": {
            "frontend_used": kmh_report.frontend_used,
            "surrogate_elapsed_sec": round(kmh_pred_sec, 2),
            "openroad_elapsed_sec": round(kmh_or_sec, 2),
            "pred_total_area_um2": kmh_report.total_area_um2,
            "pred_logic_area_um2": kmh_report.logic_area_um2,
            "true_logic_area_um2": round(true_logic_area_total, 2),
            "logic_area_rollup_err_pct": round(abs(kmh_report.logic_area_um2 - true_logic_area_total) / max(true_logic_area_total, 1e-3) * 100.0, 1),
            "sram_area_um2": kmh_report.sram_area_um2,
            "sram_kbits": kmh_report.total_sram_kbits,
            "sram_macros": [
                {"inst": m.instance_name, "mod": m.module_name, "kbits": round(m.total_bits / 1024.0, 1), "area_um2": m.area_um2, "access_ns": m.access_time_ns, "pwr_mw": m.total_power_mw}
                for m in kmh_report.sram_macros
            ],
            "pred_worst_logic_at_ns": kmh_report.worst_block_arrival_ns,
            "true_worst_logic_at_ns": round(true_worst_block_at, 4),
            "pred_core_at_ns": kmh_report.estimated_core_arrival_ns,
            "pred_fmax_ghz": kmh_report.estimated_fmax_ghz,
            "critical_block": kmh_report.critical_block,
            "pred_logic_power_mw": kmh_report.logic_power_mw,
            "true_logic_power_mw": round(true_logic_pwr_total, 5),
            "sram_power_mw": kmh_report.sram_power_mw,
            "block_validation": kmh_block_validation,
        },
        "orfs_riscv32i_real_core": riscv_result,
    }
    (ckpt_dir / "kunminghu_and_riscv_7nm_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("KUNMINGHU_BENCHMARK_JSON:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
