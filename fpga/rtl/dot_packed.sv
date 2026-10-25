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
// Each chunk is a systolic DSP cascade: slice k adds its product to the
// registered partial sum of slices 0..k-1 (PCIN + M, P registered), so no
// path crosses more than one DSP per cycle. The cascade needs its operands
// skewed: term i must arrive (i % CHUNK) cycles after term 0, which the
// caller does once per shared operand with term_skew. (Summing a chunk in one
// cycle chained 8 DSPs combinationally and limited the clock to ~114 MHz.)
//
// PACK = 0 instantiates two plain multipliers per term (the ablation that
// shows the DSP saving), with the same structure and latency. PACK = 2 is the
// same with the multipliers in LUTs (mul_s8u8), for layers whose DSPs are
// better spent elsewhere.
//
// Latency LAT (from term 0's arrival to s0/s1), fully pipelined:
//   1 operand registers + 1 multiply + CHUNK cascade + 1 extraction
//   + 1 chunk adder tree (+1 more when there are more than 4 chunks).
// The caller passes the LAT it expects; elaboration stops if it differs.
// =============================================================================
`timescale 1ns/1ps

module dot_packed #(
    parameter int N    = 8,     // terms per dot product
    parameter int PACK = 1,
    parameter int OW   = 32,
    parameter int LAT  = 12     // expected latency, checked below
)(
    input  logic             clk,
    input  logic [N*8-1:0]   a,    // unsigned activations, 7-bit values, skewed
    input  logic [N*8-1:0]   w0,   // signed int8, skewed
    input  logic [N*8-1:0]   w1,   // signed int8, skewed
    output logic signed [OW-1:0] s0,
    output logic signed [OW-1:0] s1
);
    localparam int CHUNK = 8;
    localparam int NC    = (N + CHUNK - 1) / CHUNK;
    localparam int NP    = NC * CHUNK;      // terms padded to whole chunks
    localparam int PW    = 48;              // DSP48E2 P width
    localparam int LW    = 18;              // low field width
    localparam int CW    = 20;              // per-chunk result width
    localparam int TREE2 = (NC > 4) ? 1 : 0;
    localparam int MY_LAT = CHUNK + 4 + TREE2;

    initial begin
        if (PACK < 0 || PACK > 2)
            $fatal(1, "dot_packed: PACK must be 0 (DSP), 1 (packed DSP) or 2 (LUT), got %0d", PACK);
        if (LAT != MY_LAT)
            $fatal(1, "dot_packed: N=%0d has latency %0d, caller expects %0d", N, MY_LAT, LAT);
    end

    logic [NC*CW-1:0] lo_c, hi_c;           // per-chunk results (extraction stage)

    genvar i, c;
    generate
        if (PACK == 1) begin : g_pack
            // Operand registers and one 27x18 multiply per term (one DSP48E2 each).
            logic signed [26:0] pk  [NP];
            logic signed [17:0] act [NP];
            (* use_dsp = "yes" *) logic signed [PW-1:0] m [NP];
            for (i = 0; i < NP; i++) begin : g_mul
                if (i < N) begin : g_term
                    always_ff @(posedge clk) begin
                        pk[i]  <= {w1[i*8+7], w1[i*8 +: 8], 18'b0} + {{19{w0[i*8+7]}}, w0[i*8 +: 8]};
                        act[i] <= {10'b0, a[i*8 +: 8]};
                        m[i]   <= pk[i] * act[i];
                    end
                end else begin : g_pad
                    always_ff @(posedge clk) m[i] <= '0;
                end
            end
            // Systolic cascade per chunk, then split H and L. A partial last
            // chunk (conv1: 9 terms) chains only its L real terms in DSPs and
            // pads the remaining CHUNK-L stages with plain registers: same
            // latency, no DSP slices spent adding zero.
            for (c = 0; c < NC; c++) begin : g_chunk
                localparam int L = (N - c*CHUNK < CHUNK) ? N - c*CHUNK : CHUNK;
                (* use_dsp = "yes" *) logic signed [PW-1:0] p [L];
                logic signed [PW-1:0] sum;
                always_ff @(posedge clk) begin
                    p[0] <= m[c*CHUNK];
                    for (int k = 1; k < L; k++) p[k] <= p[k-1] + m[c*CHUNK + k];
                end
                if (L < CHUNK) begin : g_pad
                    logic signed [PW-1:0] dly [CHUNK-L];
                    always_ff @(posedge clk) begin
                        dly[0] <= p[L-1];
                        for (int k = 1; k < CHUNK - L; k++) dly[k] <= dly[k-1];
                    end
                    assign sum = dly[CHUNK-L-1];
                end else begin : g_full
                    assign sum = p[L-1];
                end
                always_ff @(posedge clk) begin
                    lo_c[c*CW +: CW] <= CW'($signed(sum[LW-1:0]));
                    hi_c[c*CW +: CW] <= CW'($signed(sum[PW-1:LW]) + $signed({1'b0, sum[LW-1]}));
                end
            end
        end else begin : g_nopack
            // PACK = 0: two plain multipliers per term in DSPs (the ablation)
            // PACK = 2: the same in LUTs, to free DSPs for other layers
            logic signed [7:0]  w0r [NP], w1r [NP];
            logic        [7:0]  ar  [NP];
            logic signed [15:0] m0 [NP];
            logic signed [15:0] m1 [NP];
            for (i = 0; i < NP; i++) begin : g_mul
                if (i < N) begin : g_term
                    always_ff @(posedge clk) begin
                        w0r[i] <= w0[i*8 +: 8];
                        w1r[i] <= w1[i*8 +: 8];
                        ar[i]  <= a[i*8 +: 8];
                    end
                    mul_s8u8 #(.USE_DSP(PACK != 2)) u_m0 (.clk(clk), .w(w0r[i]), .a(ar[i]), .p(m0[i]));
                    mul_s8u8 #(.USE_DSP(PACK != 2)) u_m1 (.clk(clk), .w(w1r[i]), .a(ar[i]), .p(m1[i]));
                end else begin : g_pad
                    always_ff @(posedge clk) begin
                        m0[i] <= '0;
                        m1[i] <= '0;
                    end
                end
            end
            for (c = 0; c < NC; c++) begin : g_chunk
                logic signed [CW-1:0] p0 [CHUNK], p1 [CHUNK];
                always_ff @(posedge clk) begin
                    p0[0] <= m0[c*CHUNK];
                    p1[0] <= m1[c*CHUNK];
                    for (int k = 1; k < CHUNK; k++) begin
                        p0[k] <= p0[k-1] + m0[c*CHUNK + k];
                        p1[k] <= p1[k-1] + m1[c*CHUNK + k];
                    end
                    lo_c[c*CW +: CW] <= p0[CHUNK-1];
                    hi_c[c*CW +: CW] <= p1[CHUNK-1];
                end
            end
        end
    endgenerate

    // Reduce the chunks: one registered adder tree, or two levels (groups of
    // up to 4 chunks, then the group sums) when there are more than 4 chunks.
    generate
        if (!TREE2) begin : g_tree1
            logic signed [OW-1:0] sum0, sum1;
            adder_tree #(.N(NC), .IW(CW), .OW(OW)) u_t0 (.in(lo_c), .sum(sum0));
            adder_tree #(.N(NC), .IW(CW), .OW(OW)) u_t1 (.in(hi_c), .sum(sum1));
            always_ff @(posedge clk) begin
                s0 <= sum0;
                s1 <= sum1;
            end
        end else begin : g_tree2
            localparam int NG = (NC + 3) / 4;
            localparam int GW = CW + 2;
            logic [NG*GW-1:0] g0, g1;
            for (genvar g = 0; g < NG; g++) begin : g_grp
                localparam int NI = (NC - 4*g < 4) ? NC - 4*g : 4;
                logic signed [GW-1:0] t0, t1;
                adder_tree #(.N(NI), .IW(CW), .OW(GW)) u_g0 (.in(lo_c[4*g*CW +: NI*CW]), .sum(t0));
                adder_tree #(.N(NI), .IW(CW), .OW(GW)) u_g1 (.in(hi_c[4*g*CW +: NI*CW]), .sum(t1));
                always_ff @(posedge clk) begin
                    g0[g*GW +: GW] <= t0;
                    g1[g*GW +: GW] <= t1;
                end
            end
            logic signed [OW-1:0] sum0, sum1;
            adder_tree #(.N(NG), .IW(GW), .OW(OW)) u_t0 (.in(g0), .sum(sum0));
            adder_tree #(.N(NG), .IW(GW), .OW(OW)) u_t1 (.in(g1), .sum(sum1));
            always_ff @(posedge clk) begin
                s0 <= sum0;
                s1 <= sum1;
            end
        end
    endgenerate
endmodule
