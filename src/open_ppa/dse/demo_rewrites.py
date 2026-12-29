"""Four cycle-accurate, ASIC-grade microarchitectural rewrites for `dot_l8_w8_chain`.

Generated in response to the SOG critical-cone bottleneck diagnostics in
`gemini_prompt_pack.md` (7-stage 20-bit linear adder chain on 8x 16-bit products):
  1. `balanced_width_pruned_tree`: 3-level binary adder tree with exact tight bit-widths (17->18->19b)
  2. `wallace_csa_3_2_tree`:       4-layer 3:2 Carry-Save Adder (Wallace) compressor + single 19b CPA
  3. `csa_4_2_symmetric_tree`:     Parallel 4:2 compressor hierarchy + single 19b CPA
  4. `split_byte_parallel_tree`:   Byte-sliced [7:0] & [15:8] narrow 11-bit parallel trees + 11-bit merge

All four preserve exact module name (`dot_l8_w8_chain`), port list, register state (`p0..p7`, `y_out`),
and cycle-accurate bit-for-bit I/O equivalence for formal verification via Yosys `equiv_induct`.
"""

from __future__ import annotations

DOT_L8_W8_REWRITES: dict[str, str] = {
    "balanced_width_pruned_tree": """// VARIANT_STRATEGY: balanced_width_pruned_tree
module dot_l8_w8_chain (
    input  wire clk,
    input  wire rst,
    input  wire [7:0] a0,
    input  wire [7:0] a1,
    input  wire [7:0] a2,
    input  wire [7:0] a3,
    input  wire [7:0] a4,
    input  wire [7:0] a5,
    input  wire [7:0] a6,
    input  wire [7:0] a7,
    input  wire [7:0] b0,
    input  wire [7:0] b1,
    input  wire [7:0] b2,
    input  wire [7:0] b3,
    input  wire [7:0] b4,
    input  wire [7:0] b5,
    input  wire [7:0] b6,
    input  wire [7:0] b7,
    output reg  [19:0] y_out
);
    reg [15:0] p0, p1, p2, p3, p4, p5, p6, p7;

    // Level 0: 4 parallel 17-bit adders (max 2 * 65025 = 130050 < 2^17)
    wire [16:0] s0_0 = {1'b0, p0} + {1'b0, p1};
    wire [16:0] s0_1 = {1'b0, p2} + {1'b0, p3};
    wire [16:0] s0_2 = {1'b0, p4} + {1'b0, p5};
    wire [16:0] s0_3 = {1'b0, p6} + {1'b0, p7};

    // Level 1: 2 parallel 18-bit adders
    wire [17:0] s1_0 = {1'b0, s0_0} + {1'b0, s0_1};
    wire [17:0] s1_1 = {1'b0, s0_2} + {1'b0, s0_3};

    // Level 2: final 19-bit adder (max 8 * 65025 = 520200 < 2^19; bit 19 is constant 0)
    wire [18:0] sum19 = {1'b0, s1_0} + {1'b0, s1_1};

    always @(posedge clk) begin
        if (rst) begin
            p0 <= 16'd0; p1 <= 16'd0; p2 <= 16'd0; p3 <= 16'd0;
            p4 <= 16'd0; p5 <= 16'd0; p6 <= 16'd0; p7 <= 16'd0;
            y_out <= 20'd0;
        end else begin
            p0 <= a0 * b0; p1 <= a1 * b1; p2 <= a2 * b2; p3 <= a3 * b3;
            p4 <= a4 * b4; p5 <= a5 * b5; p6 <= a6 * b6; p7 <= a7 * b7;
            y_out <= {1'b0, sum19};
        end
    end
endmodule
""",
    "wallace_csa_3_2_tree": """// VARIANT_STRATEGY: wallace_csa_3_2_tree
module dot_l8_w8_chain (
    input  wire clk,
    input  wire rst,
    input  wire [7:0] a0,
    input  wire [7:0] a1,
    input  wire [7:0] a2,
    input  wire [7:0] a3,
    input  wire [7:0] a4,
    input  wire [7:0] a5,
    input  wire [7:0] a6,
    input  wire [7:0] a7,
    input  wire [7:0] b0,
    input  wire [7:0] b1,
    input  wire [7:0] b2,
    input  wire [7:0] b3,
    input  wire [7:0] b4,
    input  wire [7:0] b5,
    input  wire [7:0] b6,
    input  wire [7:0] b7,
    output reg  [19:0] y_out
);
    reg [15:0] p0, p1, p2, p3, p4, p5, p6, p7;

    wire [18:0] v0 = {3'd0, p0};
    wire [18:0] v1 = {3'd0, p1};
    wire [18:0] v2 = {3'd0, p2};
    wire [18:0] v3 = {3'd0, p3};
    wire [18:0] v4 = {3'd0, p4};
    wire [18:0] v5 = {3'd0, p5};
    wire [18:0] v6 = {3'd0, p6};
    wire [18:0] v7 = {3'd0, p7};

    // Layer 1 (8 -> 6 vectors): two 3:2 CSAs
    wire [18:0] l1_s0 = v0 ^ v1 ^ v2;
    wire [18:0] l1_c0 = ((v0 & v1) | (v1 & v2) | (v0 & v2)) << 1;
    wire [18:0] l1_s1 = v3 ^ v4 ^ v5;
    wire [18:0] l1_c1 = ((v3 & v4) | (v4 & v5) | (v3 & v5)) << 1;

    // Layer 2 (6 -> 4 vectors): two 3:2 CSAs
    wire [18:0] l2_s0 = l1_s0 ^ l1_c0 ^ l1_s1;
    wire [18:0] l2_c0 = ((l1_s0 & l1_c0) | (l1_c0 & l1_s1) | (l1_s0 & l1_s1)) << 1;
    wire [18:0] l2_s1 = l1_c1 ^ v6 ^ v7;
    wire [18:0] l2_c1 = ((l1_c1 & v6) | (v6 & v7) | (l1_c1 & v7)) << 1;

    // Layer 3 (4 -> 3 vectors): one 3:2 CSA
    wire [18:0] l3_s0 = l2_s0 ^ l2_c0 ^ l2_s1;
    wire [18:0] l3_c0 = ((l2_s0 & l2_c0) | (l2_c0 & l2_s1) | (l2_s0 & l2_s1)) << 1;

    // Layer 4 (3 -> 2 vectors): one 3:2 CSA
    wire [18:0] l4_s0 = l3_s0 ^ l3_c0 ^ l2_c1;
    wire [18:0] l4_c0 = ((l3_s0 & l3_c0) | (l3_c0 & l2_c1) | (l3_s0 & l2_c1)) << 1;

    // Single final 19-bit Carry-Propagate Adder
    wire [18:0] sum19 = l4_s0 + l4_c0;

    always @(posedge clk) begin
        if (rst) begin
            p0 <= 16'd0; p1 <= 16'd0; p2 <= 16'd0; p3 <= 16'd0;
            p4 <= 16'd0; p5 <= 16'd0; p6 <= 16'd0; p7 <= 16'd0;
            y_out <= 20'd0;
        end else begin
            p0 <= a0 * b0; p1 <= a1 * b1; p2 <= a2 * b2; p3 <= a3 * b3;
            p4 <= a4 * b4; p5 <= a5 * b5; p6 <= a6 * b6; p7 <= a7 * b7;
            y_out <= {1'b0, sum19};
        end
    end
endmodule
""",
    "csa_4_2_symmetric_tree": """// VARIANT_STRATEGY: csa_4_2_symmetric_tree
module dot_l8_w8_chain (
    input  wire clk,
    input  wire rst,
    input  wire [7:0] a0,
    input  wire [7:0] a1,
    input  wire [7:0] a2,
    input  wire [7:0] a3,
    input  wire [7:0] a4,
    input  wire [7:0] a5,
    input  wire [7:0] a6,
    input  wire [7:0] a7,
    input  wire [7:0] b0,
    input  wire [7:0] b1,
    input  wire [7:0] b2,
    input  wire [7:0] b3,
    input  wire [7:0] b4,
    input  wire [7:0] b5,
    input  wire [7:0] b6,
    input  wire [7:0] b7,
    output reg  [19:0] y_out
);
    reg [15:0] p0, p1, p2, p3, p4, p5, p6, p7;

    // Symmetric Group A (4 -> 2 vectors, 18-bit tight width)
    wire [17:0] a_v0 = {2'd0, p0}, a_v1 = {2'd0, p1}, a_v2 = {2'd0, p2}, a_v3 = {2'd0, p3};
    wire [17:0] ga_s1 = a_v0 ^ a_v1 ^ a_v2;
    wire [17:0] ga_c1 = ((a_v0 & a_v1) | (a_v1 & a_v2) | (a_v0 & a_v2)) << 1;
    wire [17:0] ga_s2 = ga_s1 ^ ga_c1 ^ a_v3;
    wire [17:0] ga_c2 = ((ga_s1 & ga_c1) | (ga_c1 & a_v3) | (ga_s1 & a_v3)) << 1;

    // Symmetric Group B (4 -> 2 vectors, 18-bit tight width)
    wire [17:0] b_v0 = {2'd0, p4}, b_v1 = {2'd0, p5}, b_v2 = {2'd0, p6}, b_v3 = {2'd0, p7};
    wire [17:0] gb_s1 = b_v0 ^ b_v1 ^ b_v2;
    wire [17:0] gb_c1 = ((b_v0 & b_v1) | (b_v1 & b_v2) | (b_v0 & b_v2)) << 1;
    wire [17:0] gb_s2 = gb_s1 ^ gb_c1 ^ b_v3;
    wire [17:0] gb_c2 = ((gb_s1 & gb_c1) | (gb_c1 & b_v3) | (gb_s1 & b_v3)) << 1;

    // Top 4 -> 2 merge (19-bit tight width)
    wire [18:0] m0 = {1'b0, ga_s2}, m1 = {1'b0, ga_c2}, m2 = {1'b0, gb_s2}, m3 = {1'b0, gb_c2};
    wire [18:0] top_s1 = m0 ^ m1 ^ m2;
    wire [18:0] top_c1 = ((m0 & m1) | (m1 & m2) | (m0 & m2)) << 1;
    wire [18:0] top_s2 = top_s1 ^ top_c1 ^ m3;
    wire [18:0] top_c2 = ((top_s1 & top_c1) | (top_c1 & m3) | (top_s1 & m3)) << 1;

    wire [18:0] sum19 = top_s2 + top_c2;

    always @(posedge clk) begin
        if (rst) begin
            p0 <= 16'd0; p1 <= 16'd0; p2 <= 16'd0; p3 <= 16'd0;
            p4 <= 16'd0; p5 <= 16'd0; p6 <= 16'd0; p7 <= 16'd0;
            y_out <= 20'd0;
        end else begin
            p0 <= a0 * b0; p1 <= a1 * b1; p2 <= a2 * b2; p3 <= a3 * b3;
            p4 <= a4 * b4; p5 <= a5 * b5; p6 <= a6 * b6; p7 <= a7 * b7;
            y_out <= {1'b0, sum19};
        end
    end
endmodule
""",
    "split_byte_parallel_tree": """// VARIANT_STRATEGY: split_byte_parallel_tree
module dot_l8_w8_chain (
    input  wire clk,
    input  wire rst,
    input  wire [7:0] a0,
    input  wire [7:0] a1,
    input  wire [7:0] a2,
    input  wire [7:0] a3,
    input  wire [7:0] a4,
    input  wire [7:0] a5,
    input  wire [7:0] a6,
    input  wire [7:0] a7,
    input  wire [7:0] b0,
    input  wire [7:0] b1,
    input  wire [7:0] b2,
    input  wire [7:0] b3,
    input  wire [7:0] b4,
    input  wire [7:0] b5,
    input  wire [7:0] b6,
    input  wire [7:0] b7,
    output reg  [19:0] y_out
);
    reg [15:0] p0, p1, p2, p3, p4, p5, p6, p7;

    // Low-byte balanced narrow adder tree (9 -> 10 -> 11 bits, max 8 * 255 = 2040 < 2^11)
    wire [8:0]  lo0 = {1'b0, p0[7:0]} + {1'b0, p1[7:0]};
    wire [8:0]  lo1 = {1'b0, p2[7:0]} + {1'b0, p3[7:0]};
    wire [8:0]  lo2 = {1'b0, p4[7:0]} + {1'b0, p5[7:0]};
    wire [8:0]  lo3 = {1'b0, p6[7:0]} + {1'b0, p7[7:0]};
    wire [9:0]  lo4 = {1'b0, lo0} + {1'b0, lo1};
    wire [9:0]  lo5 = {1'b0, lo2} + {1'b0, lo3};
    wire [10:0] lo_sum = {1'b0, lo4} + {1'b0, lo5};

    // High-byte balanced narrow adder tree (9 -> 10 -> 11 bits, parallel with low-byte tree)
    wire [8:0]  hi0 = {1'b0, p0[15:8]} + {1'b0, p1[15:8]};
    wire [8:0]  hi1 = {1'b0, p2[15:8]} + {1'b0, p3[15:8]};
    wire [8:0]  hi2 = {1'b0, p4[15:8]} + {1'b0, p5[15:8]};
    wire [8:0]  hi3 = {1'b0, p6[15:8]} + {1'b0, p7[15:8]};
    wire [9:0]  hi4 = {1'b0, hi0} + {1'b0, hi1};
    wire [9:0]  hi5 = {1'b0, hi2} + {1'b0, hi3};
    wire [10:0] hi_sum = {1'b0, hi4} + {1'b0, hi5};

    // Narrow 11-bit upper merge (max 2040 + 7 = 2047 < 2^11, zero overflow)
    wire [10:0] hi_merged = hi_sum + {8'd0, lo_sum[10:8]};
    wire [18:0] sum19 = {hi_merged, lo_sum[7:0]};

    always @(posedge clk) begin
        if (rst) begin
            p0 <= 16'd0; p1 <= 16'd0; p2 <= 16'd0; p3 <= 16'd0;
            p4 <= 16'd0; p5 <= 16'd0; p6 <= 16'd0; p7 <= 16'd0;
            y_out <= 20'd0;
        end else begin
            p0 <= a0 * b0; p1 <= a1 * b1; p2 <= a2 * b2; p3 <= a3 * b3;
            p4 <= a4 * b4; p5 <= a5 * b5; p6 <= a6 * b6; p7 <= a7 * b7;
            y_out <= {1'b0, sum19};
        end
    end
endmodule
""",
}
