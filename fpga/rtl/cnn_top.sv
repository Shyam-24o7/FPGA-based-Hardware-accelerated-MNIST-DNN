// =============================================================================
// cnn_top : INT8 CNN as a fully pipelined streaming dataflow.
//
//   pixels -> >>1 -> conv1 3x3 1->16 -> pool -> conv2 3x3 16->32 -> pool
//          -> fc1 1568->64 -> fc2 64->10 -> argmax
//
// Conv, ReLU, requantization and pooling are fused: feature maps never
// leave the chip and are never stored whole; only line buffers (two rows
// per conv) and one pooling row buffer exist. conv1 and conv2 are sized so
// both need ~1.6-1.7k cycles per image, which balances the pipeline.
//
// B image lanes: B images move through the network in lockstep (lane b of
// every stream in the low-to-high b-th slice), sharing every weight read.
// Max pooling is per byte, so a B-lane pool is a pool over B*C channels.
// B = 1 is the latency-optimised design.
// =============================================================================
`timescale 1ns/1ps

module cnn_top #(
    parameter int    PACK    = 1,
    parameter int    B       = 1,
    // Output-channel parallelism per conv, must match model/hw_config.json.
    // conv1: all 16 channels per cycle (1 cycle per pixel); conv2: 8 of 32.
    parameter int    C1_POUT = 16,
    parameter int    C2_POUT = 8,
    parameter int    F1_IN   = 16,
    parameter int    F1_OUT  = 16,
    parameter int    F2_IN   = 16,
    parameter int    F2_OUT  = 10,     // 2 or 10 (argmax takes 10/F2_OUT beats)
    // Multiplier mode per layer (dot_packed PACK: 1 packed DSP, 0 DSP, 2 LUT)
    parameter int    C1_PACK = PACK,
    parameter int    C2_PACK = PACK,
    parameter int    F1_PACK = PACK,
    parameter int    F2_PACK = PACK,
    parameter string CONV1_W = "mem/cnn_conv1_w.mem",
    parameter string CONV1_P = "mem/cnn_conv1_p.mem",
    parameter string CONV2_W = "mem/cnn_conv2_w.mem",
    parameter string CONV2_P = "mem/cnn_conv2_p.mem",
    parameter string FC1_W   = "mem/cnn_fc1_w.mem",
    parameter string FC1_P   = "mem/cnn_fc1_p.mem",
    parameter string FC2_W   = "mem/cnn_fc2_w.mem",
    parameter string FC2_P   = "mem/cnn_fc2_p.mem"
)(
    input  logic             clk,
    input  logic             rst_n,
    input  logic             start,
    input  logic [15:0]      num_images,   // multiple of B
    output logic             running,
    output logic             done,
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [B*64-1:0]  s_data,
    output logic             r_valid,
    input  logic             r_ready,
    output logic [B*4-1:0]   r_class,
    output logic [B*320-1:0] r_logits,
    output logic [31:0]      cyc_total,
    output logic [31:0]      cyc_first,
    output logic [127:0]     layer_busy_cnt,
    output logic [127:0]     layer_mac_cnt
);
    logic [3:0] busy, mac;

    logic            in_v, in_r;
    logic [B*64-1:0] in_q;
    for (genvar i = 0; i < B*8; i++) begin : g_q
        assign in_q[i*8 +: 8] = {1'b0, s_data[i*8 + 1 +: 7]};
    end

    // 8 pixels per beat -> 1 pixel per beat (CIN = 1)
    logic         px_v, px_r;
    logic [B*8-1:0] px_d;
    stream_gearbox #(.IN_N(8), .OUT_N(1), .LANES(B)) u_gb_in (
        .clk(clk), .rst_n(rst_n),
        .s_valid(in_v), .s_ready(in_r), .s_data(in_q),
        .m_valid(px_v), .m_ready(px_r), .m_data(px_d));

    // conv1 : 28x28x1 -> 28x28x16, then pool -> 14x14x16
    logic             c1_v, c1_r;
    logic [B*128-1:0] c1_d;
    conv3x3_layer #(.H(28), .W(28), .CIN(1), .COUT(16), .P_OUT(C1_POUT), .B(B), .PACK(C1_PACK),
                    .WFILE(CONV1_W), .PFILE(CONV1_P)) u_conv1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(px_v), .s_ready(px_r), .s_data(px_d),
        .m_valid(c1_v), .m_ready(c1_r), .m_data(c1_d),
        .busy(busy[0]), .mac_active(mac[0]));

    logic             p1_v, p1_r;
    logic [B*128-1:0] p1_d;
    maxpool2x2 #(.H(28), .W(28), .C(B*16)) u_pool1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(c1_v), .s_ready(c1_r), .s_data(c1_d),
        .m_valid(p1_v), .m_ready(p1_r), .m_data(p1_d));

    logic             b1_v, b1_r;
    logic [B*128-1:0] b1_d;
    stream_fifo #(.WIDTH(B*128), .DEPTH(16)) u_buf1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(p1_v), .s_ready(p1_r), .s_data(p1_d),
        .m_valid(b1_v), .m_ready(b1_r), .m_data(b1_d));

    // conv2 : 14x14x16 -> 14x14x32, then pool -> 7x7x32
    logic             c2_v, c2_r;
    logic [B*256-1:0] c2_d;
    conv3x3_layer #(.H(14), .W(14), .CIN(16), .COUT(32), .P_OUT(C2_POUT), .B(B), .PACK(C2_PACK),
                    .WFILE(CONV2_W), .PFILE(CONV2_P)) u_conv2 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(b1_v), .s_ready(b1_r), .s_data(b1_d),
        .m_valid(c2_v), .m_ready(c2_r), .m_data(c2_d),
        .busy(busy[1]), .mac_active(mac[1]));

    logic             p2_v, p2_r;
    logic [B*256-1:0] p2_d;
    maxpool2x2 #(.H(14), .W(14), .C(B*32)) u_pool2 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(c2_v), .s_ready(c2_r), .s_data(c2_d),
        .m_valid(p2_v), .m_ready(p2_r), .m_data(p2_d));

    // NHWC flatten is just the stream order; 32 bytes/beat -> F1_IN bytes/beat
    logic               g1_v, g1_r;
    logic [B*F1_IN*8-1:0] g1_d;
    stream_gearbox #(.IN_N(32), .OUT_N(F1_IN), .LANES(B)) u_gb1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(p2_v), .s_ready(p2_r), .s_data(p2_d),
        .m_valid(g1_v), .m_ready(g1_r), .m_data(g1_d));

    // fc1 : 1568 -> 64
    logic                  f1_v, f1_r;
    logic [B*F1_OUT*8-1:0] f1_d;
    fc_layer #(.K(1568), .N(64), .P_IN(F1_IN), .P_OUT(F1_OUT), .B(B), .PACK(F1_PACK),
               .WFILE(FC1_W), .PFILE(FC1_P)) u_fc1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(g1_v), .s_ready(g1_r), .s_data(g1_d),
        .m_valid(f1_v), .m_ready(f1_r), .m_data(f1_d),
        .busy(busy[2]), .mac_active(mac[2]));

    logic                 g2_v, g2_r;
    logic [B*F2_IN*8-1:0] g2_d;
    stream_gearbox #(.IN_N(F1_OUT), .OUT_N(F2_IN), .LANES(B)) u_gb2 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(f1_v), .s_ready(f1_r), .s_data(f1_d),
        .m_valid(g2_v), .m_ready(g2_r), .m_data(g2_d));

    // fc2 : 64 -> 10, raw logits
    logic                    f2_v, f2_r;
    logic [B*F2_OUT*32-1:0]  f2_d;
    fc_layer #(.K(64), .N(10), .P_IN(F2_IN), .P_OUT(F2_OUT), .B(B), .LAST(1), .PACK(F2_PACK),
               .WFILE(FC2_W), .PFILE(FC2_P)) u_fc2 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(g2_v), .s_ready(g2_r), .s_data(g2_d),
        .m_valid(f2_v), .m_ready(f2_r), .m_data(f2_d),
        .busy(busy[3]), .mac_active(mac[3]));

    argmax_stream #(.N(10), .P(F2_OUT), .LANES(B)) u_argmax (
        .clk(clk), .rst_n(rst_n),
        .s_valid(f2_v), .s_ready(f2_r), .s_data(f2_d),
        .m_valid(r_valid), .m_ready(r_ready), .m_class(r_class), .m_logits(r_logits));

    accel_ctrl #(.NL(4), .BEATS(784 / 8), .B(B)) u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .start(start), .num_images(num_images), .running(running), .done(done),
        .ext_valid(s_valid), .ext_ready(s_ready), .pipe_valid(in_v), .pipe_ready(in_r),
        .result_fire(r_valid && r_ready),
        .layer_busy(busy), .layer_mac(mac),
        .cyc_total(cyc_total), .cyc_first(cyc_first),
        .layer_busy_cnt(layer_busy_cnt), .layer_mac_cnt(layer_mac_cnt));
endmodule
