// =============================================================================
// dot_packed : two INT8 dot products that share one activation vector.
//
//   s0 = sum_i w0[i] * a[i]        s1 = sum_i w1[i] * a[i]
//
// PACK = 1 uses the DSP48E2 INT8 packing trick (Xilinx WP486): one 27x18
// multiplier computes (w1 * 2^18 + w0) * a, i.e. two INT8 MACs per DSP.
// This is the FPGA counterpart of CUDA's __dp4a: more INT8 MACs per
// arithmetic unit per cycle.
//
//   packed product  p = w1*a*2^18 + w0*a
//   chunk sum       c = H*2^18 + L,   L = sum(w0*a) over CHUNK terms
//   extraction      L = signext(c[17:0])
//                   H = c[47:18] + c[17]     (borrow from a negative L)
//
// L must stay inside [-2^17, 2^17). With |w| <= 127 and a in [0, 127] one
// product is at most 16129, so CHUNK = 8 terms gives |L| <= 129032 < 131072.
// Activations must therefore be 7-bit unsigned, which golden.py guarantees.
//
// PACK = 0 instantiates two plain multipliers per term (the ablation that
// shows the DSP saving).
//
// Latency: 3 cycles, fully pipelined (one new vector every cycle).
// =============================================================================
`timescale 1ns/1ps

module dot_packed #(
    parameter int N    = 8,     // terms per dot product
    parameter int PACK = 1,
    parameter int OW   = 32
)(
    input  logic             clk,
    input  logic [N*8-1:0]   a,    // unsigned activations, 7-bit values
    input  logic [N*8-1:0]   w0,   // signed int8
    input  logic [N*8-1:0]   w1,   // signed int8
    output logic signed [OW-1:0] s0,
    output logic signed [OW-1:0] s1
);
    localparam int CHUNK = 8;
    localparam int NC    = (N + CHUNK - 1) / CHUNK;
    localparam int NP    = NC * CHUNK;      // terms padded to whole chunks
    localparam int PW    = 48;              // DSP48E2 P width
    localparam int LW    = 18;              // low field width
    localparam int CW    = 20;              // per-chunk result width

    logic [NC*CW-1:0] lo_c, hi_c;           // stage 2 registers

    genvar i, c;
    generate
        if (PACK) begin : g_pack
            // Stage 1: one 27x18 multiply per term (maps to one DSP48E2).
            (* use_dsp = "yes" *) logic signed [PW-1:0] prod [NP];
            for (i = 0; i < NP; i++) begin : g_mul
                if (i < N) begin : g_term
                    logic signed [26:0] pk;
                    logic signed [17:0] act;
                    assign pk  = {w1[i*8+7], w1[i*8 +: 8], 18'b0} + {{19{w0[i*8+7]}}, w0[i*8 +: 8]};
                    assign act = {10'b0, a[i*8 +: 8]};
                    always_ff @(posedge clk) prod[i] <= pk * act;
                end else begin : g_pad
                    always_ff @(posedge clk) prod[i] <= '0;
                end
            end
            // Stage 2: sum each chunk of packed products, then split H and L.
            for (c = 0; c < NC; c++) begin : g_chunk
                logic signed [PW-1:0] csum;
                always_comb begin
                    csum = '0;
                    for (int k = 0; k < CHUNK; k++) csum = csum + prod[c*CHUNK + k];
                end
                always_ff @(posedge clk) begin
                    lo_c[c*CW +: CW] <= CW'($signed(csum[LW-1:0]));
                    hi_c[c*CW +: CW] <= CW'($signed(csum[PW-1:LW]) + $signed({1'b0, csum[LW-1]}));
                end
            end
        end else begin : g_nopack
            (* use_dsp = "yes" *) logic signed [15:0] p0 [NP];
            (* use_dsp = "yes" *) logic signed [15:0] p1 [NP];
            for (i = 0; i < NP; i++) begin : g_mul
                if (i < N) begin : g_term
                    always_ff @(posedge clk) begin
                        p0[i] <= $signed(w0[i*8 +: 8]) * $signed({1'b0, a[i*8 +: 8]});
                        p1[i] <= $signed(w1[i*8 +: 8]) * $signed({1'b0, a[i*8 +: 8]});
                    end
                end else begin : g_pad
                    always_ff @(posedge clk) begin
                        p0[i] <= '0;
                        p1[i] <= '0;
                    end
                end
            end
            for (c = 0; c < NC; c++) begin : g_chunk
                logic signed [CW-1:0] cs0, cs1;
                always_comb begin
                    cs0 = '0;
                    cs1 = '0;
                    for (int k = 0; k < CHUNK; k++) begin
                        cs0 = cs0 + p0[c*CHUNK + k];
                        cs1 = cs1 + p1[c*CHUNK + k];
                    end
                end
                always_ff @(posedge clk) begin
                    lo_c[c*CW +: CW] <= cs0;
                    hi_c[c*CW +: CW] <= cs1;
                end
            end
        end
    endgenerate

    // Stage 3: reduce the chunks.
    logic signed [OW-1:0] sum0, sum1;
    adder_tree #(.N(NC), .IW(CW), .OW(OW)) u_t0 (.in(lo_c), .sum(sum0));
    adder_tree #(.N(NC), .IW(CW), .OW(OW)) u_t1 (.in(hi_c), .sum(sum1));
    always_ff @(posedge clk) begin
        s0 <= sum0;
        s1 <= sum1;
    end
endmodule
