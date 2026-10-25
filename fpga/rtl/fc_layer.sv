// =============================================================================
// fc_layer : fully-connected layer engine, y = requant(W x + b).
//
// GPU analogy: this is a tiled GEMV/GEMM.
//   act_mem (2 banks)  ~ shared-memory tile of the input vector, double
//                        buffered so image n+1 loads while image n computes
//   P_OUT lanes        ~ threads of a block, one output neuron each
//   P_IN per cycle     ~ the K-tile each thread consumes per iteration
//   weight word        ~ a coalesced load: all P_OUT x P_IN weights the
//                        lanes need this cycle arrive in one wide BRAM read
//
// Dataflow is output stationary: every lane keeps its accumulator in a
// register while the K dimension streams past, and the same activation
// word is broadcast to all lanes (P_OUT-fold reuse). Lane pairs share that
// activation, which is what lets dot_packed fit two MACs into one DSP.
//
// Schedule for one image:  for g in 0..G-1 : for kb in 0..KB-1 : MAC
// One weight word per cycle, no bubbles between groups. Results leave
// through a small FIFO; a credit counter stalls issue only if the
// downstream consumer stops accepting.
//
// Image lanes (B): B images are processed in lockstep. Each weight word is
// read once and used by all B images (the hardware version of batching:
// weights are the expensive operand, so they are shared, and only the
// activations, dot products, accumulators and requantizers are replicated).
// Stream beats carry lane b in bits [b*W +: W]; the control path is shared.
//
// Memory files (written by model/export.py):
//   WFILE : G*KB words of P_OUT*P_IN bytes, word[g*KB+kb], lane j at byte
//           j*P_IN+i = W[g*P_OUT+j][kb*P_IN+i]
//   PFILE : G words of P_OUT*64 bits, lane j = {8'b0, sh, M, bias}
// =============================================================================
`timescale 1ns/1ps

module fc_layer #(
    parameter int    K      = 784,
    parameter int    N      = 256,
    parameter int    P_IN   = 8,
    parameter int    P_OUT  = 16,
    parameter int    B      = 1,     // image lanes in lockstep
    parameter int    LAST   = 0,     // 1: emit raw int32 logits, no requant
    parameter int    PACK   = 1,
    parameter string WFILE  = "",
    parameter string PFILE  = "",
    localparam int   OUT_W  = LAST ? 32 : 8
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     s_valid,
    output logic                     s_ready,
    input  logic [B*P_IN*8-1:0]      s_data,
    output logic                     m_valid,
    input  logic                     m_ready,
    output logic [B*P_OUT*OUT_W-1:0] m_data,
    output logic                     busy,        // perf: layer has work
    output logic                     mac_active   // perf: MAC array issued
);
    localparam int KB    = K / P_IN;
    localparam int G     = N / P_OUT;
    localparam int NPAIR = P_OUT / 2;
    // dot_packed latency for P_IN terms (8-term systolic chunks, see dot_packed)
    localparam int DOT_LAT = 12 + (((P_IN + 7) / 8 > 4) ? 1 : 0);
    localparam int D     = 1 + DOT_LAT;  // issue -> dot product valid
    // Result credits: groups in flight through the pipeline plus FIFO slack
    localparam int FDEP  = 4 + (D + 3 + KB - 1) / KB;
    localparam int AW    = (KB > 1) ? $clog2(KB) : 1;
    localparam int WAW   = (G*KB > 1) ? $clog2(G*KB) : 1;

    initial begin
        if (K % P_IN != 0 || N % P_OUT != 0 || P_OUT % 2 != 0)
            $fatal(1, "fc_layer: K %% P_IN, N %% P_OUT and P_OUT %% 2 must be 0");
    end

    // ------------------------------------------------------------------
    // Memories
    // ------------------------------------------------------------------
    logic [B*P_IN*8-1:0]     act_mem [2*(1<<AW)];  // {bank, index}
    logic [P_OUT*P_IN*8-1:0] w_mem   [G*KB];
    logic [P_OUT*64-1:0]     p_mem   [G];
    initial begin
        if (WFILE != "") $readmemh(WFILE, w_mem);
        if (PFILE != "") $readmemh(PFILE, p_mem);
    end

    // ------------------------------------------------------------------
    // Fill side: double-buffered activation banks
    // ------------------------------------------------------------------
    logic [1:0]                full;
    logic                      fsel, csel;
    logic [AW-1:0]             wr_idx;
    logic                      clr_bank;

    assign s_ready = !full[fsel];

    always_ff @(posedge clk) begin
        if (s_valid && s_ready) act_mem[{fsel, wr_idx}] <= s_data;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            full   <= '0;
            fsel   <= 1'b0;
            wr_idx <= '0;
        end else begin
            logic [1:0] full_n;
            full_n = full;
            if (s_valid && s_ready) begin
                if (wr_idx == KB - 1) begin
                    wr_idx       <= '0;
                    full_n[fsel] = 1'b1;
                    fsel         <= ~fsel;
                end else begin
                    wr_idx <= wr_idx + 1'b1;
                end
            end
            if (clr_bank) full_n[csel] = 1'b0;
            full <= full_n;
        end
    end

    // ------------------------------------------------------------------
    // Compute FSM: S_IDLE -> S_RUN (G groups x KB beats) -> S_IDLE
    // ------------------------------------------------------------------
    typedef enum logic [0:0] { S_IDLE, S_RUN } state_t;
    state_t state;

    logic [$clog2(G+1)-1:0]  g;
    logic [AW-1:0]           kb;
    logic [WAW-1:0]          w_addr;   // = g*KB + kb, kept as a counter
    logic [$clog2(FDEP+1)-1:0] fifo_count;
    logic [$clog2(FDEP+2)-1:0] inflight;
    logic                    issue, grp_push;

    wire credit_ok = (fifo_count + inflight) < FDEP;
    assign issue   = (state == S_RUN) && (kb != 0 || credit_ok);
    assign clr_bank = issue && (kb == KB - 1) && (g == G - 1);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            csel  <= 1'b0;
            g     <= '0;
            kb    <= '0;
            w_addr <= '0;
        end else begin
            case (state)
                S_IDLE: if (full[csel]) begin
                    state  <= S_RUN;
                    g      <= '0;
                    kb     <= '0;
                    w_addr <= '0;
                end
                S_RUN: if (issue) begin
                    w_addr <= w_addr + 1'b1;
                    if (kb == KB - 1) begin
                        kb <= '0;
                        if (g == G - 1) begin
                            state <= S_IDLE;
                            csel  <= ~csel;
                        end else begin
                            g <= g + 1'b1;
                        end
                    end else begin
                        kb <= kb + 1'b1;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) inflight <= '0;
        else        inflight <= inflight + (issue && kb == 0) - grp_push;
    end

    assign busy       = (state == S_RUN) || (inflight != 0) || (full != 0);
    assign mac_active = issue;

    // ------------------------------------------------------------------
    // Datapath pipeline
    //   t+1   : memory read            (act_rd, w_rd)
    //   t+D   : dot products           (dot_packed, DOT_LAT cycles)
    //   t+D+1 : accumulators updated   (first beat loads the bias)
    // ------------------------------------------------------------------
    logic [B*P_IN*8-1:0]     act_rd, act_sk;
    logic [P_OUT*P_IN*8-1:0] w_rd, w_sk;
    always_ff @(posedge clk) begin
        act_rd <= act_mem[{csel, kb}];
        w_rd   <= w_mem[w_addr];
    end

    // Operand skew for the systolic dot products: the weight word once,
    // shared by all image lanes; each lane's activations once, shared by
    // all output pairs.
    term_skew #(.ROWS(P_OUT), .NT(P_IN)) u_wsk (.clk(clk), .d(w_rd),   .q(w_sk));
    term_skew #(.ROWS(B),     .NT(P_IN)) u_ask (.clk(clk), .d(act_rd), .q(act_sk));

    logic [D-1:0] v_p, first_p, last_p;
    logic [$clog2(G+1)-1:0] g_p [D];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_p <= '0; first_p <= '0; last_p <= '0;
        end else begin
            v_p     <= {v_p[D-2:0],     issue};
            first_p <= {first_p[D-2:0], issue && kb == 0};
            last_p  <= {last_p[D-2:0],  issue && kb == KB - 1};
        end
    end
    always_ff @(posedge clk) begin
        g_p[0] <= g;
        for (int s = 1; s < D; s++) g_p[s] <= g_p[s-1];
    end

    // Parameter read lines up with the dot-product output (stage t+D).
    logic [P_OUT*64-1:0] p_rd;
    always_ff @(posedge clk) p_rd <= p_mem[g_p[D-2]];

    // dot[b*P_OUT + j] : image lane b, output lane j
    logic signed [31:0] dot [B*P_OUT];
    genvar u;
    generate
        for (u = 0; u < NPAIR; u++) begin : g_pair
            logic [P_IN*8-1:0] w0, w1;
            for (genvar i = 0; i < P_IN; i++) begin : g_sel
                assign w0[i*8 +: 8] = w_sk[((2*u)   * P_IN + i)*8 +: 8];
                assign w1[i*8 +: 8] = w_sk[((2*u+1) * P_IN + i)*8 +: 8];
            end
            for (genvar b = 0; b < B; b++) begin : g_img
                dot_packed #(.N(P_IN), .PACK(PACK), .OW(32), .LAT(DOT_LAT)) u_dot (
                    .clk(clk), .a(act_sk[b*P_IN*8 +: P_IN*8]), .w0(w0), .w1(w1),
                    .s0(dot[b*P_OUT + 2*u]), .s1(dot[b*P_OUT + 2*u + 1])
                );
            end
        end
    endgenerate

    logic signed [31:0] acc [B*P_OUT];
    logic               acc_done;
    logic [P_OUT*24-1:0] mq_hold;      // {sh, M} of the group being finished
    always_ff @(posedge clk) begin
        if (v_p[D-1]) begin
            for (int b = 0; b < B; b++)
                for (int j = 0; j < P_OUT; j++)
                    acc[b*P_OUT + j] <= (first_p[D-1] ? $signed(p_rd[j*64 +: 32]) : acc[b*P_OUT + j])
                                        + dot[b*P_OUT + j];
        end
        if (v_p[D-1] && last_p[D-1])
            for (int j = 0; j < P_OUT; j++) mq_hold[j*24 +: 24] <= p_rd[j*64 + 32 +: 24];
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) acc_done <= 1'b0;
        else        acc_done <= v_p[D-1] && last_p[D-1];
    end

    // ------------------------------------------------------------------
    // Epilogue: requantize (hidden layers) and push one beat per group
    // ------------------------------------------------------------------
    logic [B*P_OUT*OUT_W-1:0] res;
    logic                     res_v;
    generate
        if (LAST) begin : g_raw
            always_comb for (int i = 0; i < B*P_OUT; i++) res[i*32 +: 32] = acc[i];
            assign res_v = acc_done;
        end else begin : g_rq
            logic [2:0] rq_v;
            for (genvar i = 0; i < B*P_OUT; i++) begin : g_lane
                localparam int J = i % P_OUT;
                requant u_rq (
                    .clk(clk), .acc(acc[i]),
                    .m(mq_hold[J*24 +: 16]), .sh(mq_hold[J*24 + 16 +: 8]),
                    .y(res[i*8 +: 8])
                );
            end
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) rq_v <= '0;
                else        rq_v <= {rq_v[1:0], acc_done};
            end
            assign res_v = rq_v[2];
        end
    endgenerate

    assign grp_push = res_v;

    logic fifo_empty;
    sync_fifo #(.WIDTH(B*P_OUT*OUT_W), .DEPTH(FDEP)) u_out (
        .clk(clk), .rst_n(rst_n),
        .wr_en(res_v), .wr_data(res),
        .rd_en(m_valid && m_ready), .rd_data(m_data),
        .empty(fifo_empty), .full(), .count(fifo_count)
    );
    assign m_valid = !fifo_empty;
endmodule
