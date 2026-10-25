// =============================================================================
// conv3x3_layer : streaming 3x3 convolution, stride 1, zero padding 1,
//                 with bias + requantization + ReLU fused into the pipeline.
//
// GPU analogy:
//   line buffers + 3x3 window  ~ im2col, but on the fly: every input pixel
//                                is read from the stream exactly once and
//                                the 9 overlapping patches are formed by
//                                shifting registers, never materialised
//   P_OUT output lanes         ~ threads computing P_OUT output channels
//   fused bias/requant/ReLU    ~ a fused GEMM epilogue (no int32 tensor is
//                                ever written out)
//
// Input  : one pixel per beat, CIN channels (CIN bytes), raster order, HxW
// Output : one pixel per beat, COUT channels, raster order, HxW
//
// Per output pixel the engine issues G = COUT/P_OUT groups, one per cycle,
// each computing P_OUT channels as 9*CIN-term dot products. Padding
// positions cost one cycle and no MACs. Throughput is one output pixel
// every G cycles.
//
// Image lanes (B): B images are convolved in lockstep. Line buffers and the
// window hold B pixels side by side (lane b in bits [b*CIN*8 +: CIN*8]), the
// weight word and the lane parameters are read once and shared, and each
// lane has its own dot products, requantizers and output collector.
//
// Memory files (model/export.py):
//   WFILE : G words of P_OUT*9*CIN bytes, lane j term t*CIN+ci at byte
//           j*9*CIN + t*CIN + ci = W[g*P_OUT+j][ky][kx][ci], t = ky*3+kx
//   PFILE : G words of P_OUT*64 bits, lane j = {8'b0, sh, M, bias}
// =============================================================================
`timescale 1ns/1ps

module conv3x3_layer #(
    parameter int    H     = 28,
    parameter int    W     = 28,
    parameter int    CIN   = 1,
    parameter int    COUT  = 16,
    parameter int    P_OUT = 8,
    parameter int    B     = 1,      // image lanes in lockstep
    parameter int    PACK  = 1,
    parameter string WFILE = "",
    parameter string PFILE = ""
)(
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 s_valid,
    output logic                 s_ready,
    input  logic [B*CIN*8-1:0]   s_data,
    output logic                 m_valid,
    input  logic                 m_ready,
    output logic [B*COUT*8-1:0]  m_data,
    output logic                 busy,
    output logic                 mac_active
);
    localparam int G     = COUT / P_OUT;
    localparam int NT    = 9 * CIN;
    localparam int CW    = CIN * 8;      // one lane's pixel
    localparam int PW    = B * CW;       // all lanes' pixels
    localparam int NPAIR = P_OUT / 2;
    localparam int GW    = (G > 1) ? $clog2(G) : 1;
    // dot_packed latency for NT terms (8-term systolic chunks, see dot_packed)
    localparam int DOT_LAT = 12 + (((NT + 7) / 8 > 4) ? 1 : 0);
    // issue -> requant output: snapshot 1 + dot + bias add 1 + requant 3
    localparam int PIPE  = DOT_LAT + 5;
    // Credits must cover the pipeline: with G = 1 a pixel issues every cycle,
    // so PIPE pixels are in flight before the first one lands in the FIFO.
    localparam int FDEP  = 2 * PIPE;

    initial begin
        if (COUT % P_OUT != 0 || P_OUT % 2 != 0)
            $fatal(1, "conv3x3_layer: COUT %% P_OUT and P_OUT %% 2 must be 0");
    end

    logic [P_OUT*NT*8-1:0] w_mem [G];
    logic [P_OUT*64-1:0]   p_mem [G];
    initial begin
        if (WFILE != "") $readmemh(WFILE, w_mem);
        if (PFILE != "") $readmemh(PFILE, p_mem);
    end

    // ------------------------------------------------------------------
    // Padded-raster feeder + sliding window (streaming im2col)
    // ------------------------------------------------------------------
    logic [$clog2(H+3)-1:0] pr;
    logic [$clog2(W+3)-1:0] pc;
    logic [PW-1:0] lb0 [W+2];            // padded row pr-1
    logic [PW-1:0] lb1 [W+2];            // padded row pr-2
    logic [PW-1:0] win [3][3];           // win[ky][kx]
    logic          win_valid;
    logic [GW:0]   g_issue;

    logic [$clog2(FDEP+1)-1:0] fifo_count;
    logic [$clog2(FDEP+2)-1:0] inflight;
    logic                      push;

    wire in_image   = (pr >= 1) && (pr <= H) && (pc >= 1) && (pc <= W);
    wire credit_ok  = (fifo_count + inflight) < FDEP;
    wire issue      = win_valid && (g_issue < G) && (g_issue != 0 || credit_ok);
    wire win_done   = !win_valid || (g_issue == G) || (issue && g_issue == G - 1);
    wire advance    = win_done && (!in_image || s_valid);
    wire [PW-1:0] px = in_image ? s_data : '0;

    assign s_ready    = win_done && in_image;
    assign mac_active = issue;

    always_ff @(posedge clk) begin
        if (advance) begin
            lb1[pc] <= lb0[pc];
            lb0[pc] <= px;
            win[0][0] <= win[0][1]; win[0][1] <= win[0][2]; win[0][2] <= lb1[pc];
            win[1][0] <= win[1][1]; win[1][1] <= win[1][2]; win[1][2] <= lb0[pc];
            win[2][0] <= win[2][1]; win[2][1] <= win[2][2]; win[2][2] <= px;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pr        <= '0;
            pc        <= '0;
            win_valid <= 1'b0;
            g_issue   <= '0;
        end else begin
            if (issue) g_issue <= g_issue + 1'b1;
            if (advance) begin
                g_issue   <= '0;
                win_valid <= (pr >= 2) && (pc >= 2);
                if (pc == W + 1) begin
                    pc <= '0;
                    pr <= (pr == H + 1) ? '0 : pr + 1'b1;
                end else begin
                    pc <= pc + 1'b1;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) inflight <= '0;
        else        inflight <= inflight + (issue && g_issue == 0) - push;
    end

    assign busy = (pr != 0) || (pc != 0) || win_valid || (inflight != 0);

    // ------------------------------------------------------------------
    // Datapath
    //   t+1 : window snapshot + weight word      t+1+DOT_LAT : dot products
    //   +1  : acc = dot + bias                   +3          : requantized int8
    // ------------------------------------------------------------------
    // a_s1: lane b's 3x3xCIN patch at bits [b*NT*8 +: NT*8], term t*CIN+ci
    logic [B*NT*8-1:0]     a_s1;
    logic [P_OUT*NT*8-1:0] w_s1;
    always_ff @(posedge clk) begin
        if (issue) begin
            for (int b = 0; b < B; b++)
                for (int ky = 0; ky < 3; ky++)
                    for (int kx = 0; kx < 3; kx++)
                        a_s1[b*NT*8 + (ky*3 + kx)*CW +: CW] <= win[ky][kx][b*CW +: CW];
        end
        w_s1 <= w_mem[g_issue[GW-1:0]];
    end

    logic [PIPE-1:0] v_p, lg_p;
    logic [GW-1:0]   grp_p [PIPE];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_p  <= '0;
            lg_p <= '0;
        end else begin
            v_p  <= {v_p[PIPE-2:0],  issue};
            lg_p <= {lg_p[PIPE-2:0], issue && g_issue == G - 1};
        end
    end
    always_ff @(posedge clk) begin
        grp_p[0] <= g_issue[GW-1:0];
        for (int s = 1; s < PIPE; s++) grp_p[s] <= grp_p[s-1];
    end

    // Parameter read lines up with the dot-product output (stage t+1+DOT_LAT).
    logic [P_OUT*64-1:0] p_rd;
    always_ff @(posedge clk) p_rd <= p_mem[grp_p[DOT_LAT-1]];

    // Operand skew for the systolic dot products: the weight word once,
    // shared by all image lanes; each lane's patch once, shared by all pairs.
    logic [B*NT*8-1:0]     a_sk;
    logic [P_OUT*NT*8-1:0] w_sk;
    term_skew #(.ROWS(P_OUT), .NT(NT)) u_wsk (.clk(clk), .d(w_s1), .q(w_sk));
    term_skew #(.ROWS(B),     .NT(NT)) u_ask (.clk(clk), .d(a_s1), .q(a_sk));

    // dot[b*P_OUT + j] : image lane b, output lane j
    logic signed [31:0] dot [B*P_OUT];
    generate
        for (genvar b = 0; b < B; b++) begin : g_img
            for (genvar u = 0; u < NPAIR; u++) begin : g_pair
                dot_packed #(.N(NT), .PACK(PACK), .OW(32), .LAT(DOT_LAT)) u_dot (
                    .clk(clk), .a(a_sk[b*NT*8 +: NT*8]),
                    .w0(w_sk[(2*u)   * NT * 8 +: NT * 8]),
                    .w1(w_sk[(2*u+1) * NT * 8 +: NT * 8]),
                    .s0(dot[b*P_OUT + 2*u]), .s1(dot[b*P_OUT + 2*u + 1])
                );
            end
        end
    endgenerate

    logic signed [31:0] acc_s [B*P_OUT];
    logic [P_OUT*24-1:0] mq_s;
    always_ff @(posedge clk) begin
        for (int j = 0; j < P_OUT; j++) begin
            for (int b = 0; b < B; b++)
                acc_s[b*P_OUT + j] <= dot[b*P_OUT + j] + $signed(p_rd[j*64 +: 32]);
            mq_s[j*24 +: 24] <= p_rd[j*64 + 32 +: 24];
        end
    end

    logic [B*P_OUT*8-1:0] q;
    generate
        for (genvar i = 0; i < B*P_OUT; i++) begin : g_rq
            localparam int J = i % P_OUT;
            requant u_rq (
                .clk(clk), .acc(acc_s[i]),
                .m(mq_s[J*24 +: 16]), .sh(mq_s[J*24 + 16 +: 8]),
                .y(q[i*8 +: 8])
            );
        end
    endgenerate

    // ------------------------------------------------------------------
    // Collector: assemble the G groups of one pixel, then push
    // ------------------------------------------------------------------
    logic [B*COUT*8-1:0] vec, vec_n;
    always_comb begin
        vec_n = vec;
        for (int b = 0; b < B; b++)
            vec_n[b*COUT*8 + grp_p[PIPE-1]*P_OUT*8 +: P_OUT*8] = q[b*P_OUT*8 +: P_OUT*8];
    end
    always_ff @(posedge clk) if (v_p[PIPE-1]) vec <= vec_n;

    assign push = v_p[PIPE-1] && lg_p[PIPE-1];

    logic fifo_empty;
    sync_fifo #(.WIDTH(B*COUT*8), .DEPTH(FDEP)) u_out (
        .clk(clk), .rst_n(rst_n),
        .wr_en(push), .wr_data(vec_n),
        .rd_en(m_valid && m_ready), .rd_data(m_data),
        .empty(fifo_empty), .full(), .count(fifo_count)
    );
    assign m_valid = !fifo_empty;
endmodule
