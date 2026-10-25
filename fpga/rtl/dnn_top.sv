// =============================================================================
// dnn_top : INT8 MLP 784 -> 256 -> 128 -> 10 as a layer-pipelined dataflow.
//
//   pixels (8/beat) -> >>1 -> fc1 -> gearbox -> fc2 -> gearbox -> fc3 -> argmax
//
// Every layer owns its weights in on-chip memory and its own FSM, so three
// images can be in flight at once (one per layer). Parallelism per layer
// is set by the P*_IN / P*_OUT parameters below.
//
// B image lanes: B images move through the network in lockstep. Every input
// beat carries 8 pixels of each of the B images (lane b in s_data[b*64 +: 64]),
// every weight read is shared by the B images, and each result beat returns
// B classes and B logit vectors. B = 1 is the latency-optimised design.
// =============================================================================
`timescale 1ns/1ps

module dnn_top #(
    parameter int    PACK    = 1,
    parameter int    B       = 1,
    // Parallelism, must match model/hw_config.json (export.py lays out the
    // weight memories for these values). Latency-optimised design point:
    // fc1 512 MACs/cycle, fc2 256, fc3 160.
    parameter int    P1_IN   = 16,
    parameter int    P1_OUT  = 32,
    parameter int    P2_IN   = 16,
    parameter int    P2_OUT  = 16,
    parameter int    P3_IN   = 16,
    parameter int    P3_OUT  = 10,     // 2 or 10 (argmax takes 10/P3_OUT beats)
    // Multiplier mode per layer (dot_packed PACK: 1 packed DSP, 0 DSP, 2 LUT)
    parameter int    FC1_PACK = PACK,
    parameter int    FC2_PACK = PACK,
    parameter int    FC3_PACK = PACK,
    parameter string FC1_W   = "mem/dnn_fc1_w.mem",
    parameter string FC1_P   = "mem/dnn_fc1_p.mem",
    parameter string FC2_W   = "mem/dnn_fc2_w.mem",
    parameter string FC2_P   = "mem/dnn_fc2_p.mem",
    parameter string FC3_W   = "mem/dnn_fc3_w.mem",
    parameter string FC3_P   = "mem/dnn_fc3_p.mem"
)(
    input  logic             clk,
    input  logic             rst_n,
    // control
    input  logic             start,
    input  logic [15:0]      num_images,   // multiple of B
    output logic             running,
    output logic             done,
    // input pixels, 8 uint8 per image lane per beat, raster order
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [B*64-1:0]  s_data,
    // result, one beat per group of B images
    output logic             r_valid,
    input  logic             r_ready,
    output logic [B*4-1:0]   r_class,
    output logic [B*320-1:0] r_logits,
    // performance counters
    output logic [31:0]      cyc_total,
    output logic [31:0]      cyc_first,
    output logic [95:0]      layer_busy_cnt,
    output logic [95:0]      layer_mac_cnt
);
    logic [2:0] busy, mac;

    // Input gate and preprocessing: pixel >> 1 gives the 7-bit activations.
    logic          in_v, in_r;
    logic [B*64-1:0] in_q;
    for (genvar i = 0; i < B*8; i++) begin : g_q
        assign in_q[i*8 +: 8] = {1'b0, s_data[i*8 + 1 +: 7]};
    end

    // Input beat (8 pixels) -> fc1 input width
    logic                   x_v, x_r;
    logic [B*P1_IN*8-1:0]   x_d;
    stream_gearbox #(.IN_N(8), .OUT_N(P1_IN), .LANES(B)) u_gb0 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(in_v), .s_ready(in_r), .s_data(in_q),
        .m_valid(x_v), .m_ready(x_r), .m_data(x_d));

    // fc1 : 784 -> 256
    logic                   f1_v, f1_r;
    logic [B*P1_OUT*8-1:0]  f1_d;
    fc_layer #(.K(784), .N(256), .P_IN(P1_IN), .P_OUT(P1_OUT), .B(B), .PACK(FC1_PACK),
               .WFILE(FC1_W), .PFILE(FC1_P)) u_fc1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(x_v), .s_ready(x_r), .s_data(x_d),
        .m_valid(f1_v), .m_ready(f1_r), .m_data(f1_d),
        .busy(busy[0]), .mac_active(mac[0]));

    logic                   g1_v, g1_r;
    logic [B*P2_IN*8-1:0]   g1_d;
    stream_gearbox #(.IN_N(P1_OUT), .OUT_N(P2_IN), .LANES(B)) u_gb1 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(f1_v), .s_ready(f1_r), .s_data(f1_d),
        .m_valid(g1_v), .m_ready(g1_r), .m_data(g1_d));

    // fc2 : 256 -> 128
    logic                   f2_v, f2_r;
    logic [B*P2_OUT*8-1:0]  f2_d;
    fc_layer #(.K(256), .N(128), .P_IN(P2_IN), .P_OUT(P2_OUT), .B(B), .PACK(FC2_PACK),
               .WFILE(FC2_W), .PFILE(FC2_P)) u_fc2 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(g1_v), .s_ready(g1_r), .s_data(g1_d),
        .m_valid(f2_v), .m_ready(f2_r), .m_data(f2_d),
        .busy(busy[1]), .mac_active(mac[1]));

    logic                   g2_v, g2_r;
    logic [B*P3_IN*8-1:0]   g2_d;
    stream_gearbox #(.IN_N(P2_OUT), .OUT_N(P3_IN), .LANES(B)) u_gb2 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(f2_v), .s_ready(f2_r), .s_data(f2_d),
        .m_valid(g2_v), .m_ready(g2_r), .m_data(g2_d));

    // fc3 : 128 -> 10, raw logits
    logic                    f3_v, f3_r;
    logic [B*P3_OUT*32-1:0]  f3_d;
    fc_layer #(.K(128), .N(10), .P_IN(P3_IN), .P_OUT(P3_OUT), .B(B), .LAST(1), .PACK(FC3_PACK),
               .WFILE(FC3_W), .PFILE(FC3_P)) u_fc3 (
        .clk(clk), .rst_n(rst_n),
        .s_valid(g2_v), .s_ready(g2_r), .s_data(g2_d),
        .m_valid(f3_v), .m_ready(f3_r), .m_data(f3_d),
        .busy(busy[2]), .mac_active(mac[2]));

    argmax_stream #(.N(10), .P(P3_OUT), .LANES(B)) u_argmax (
        .clk(clk), .rst_n(rst_n),
        .s_valid(f3_v), .s_ready(f3_r), .s_data(f3_d),
        .m_valid(r_valid), .m_ready(r_ready), .m_class(r_class), .m_logits(r_logits));

    accel_ctrl #(.NL(3), .BEATS(784 / 8), .B(B)) u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .start(start), .num_images(num_images), .running(running), .done(done),
        .ext_valid(s_valid), .ext_ready(s_ready), .pipe_valid(in_v), .pipe_ready(in_r),
        .result_fire(r_valid && r_ready),
        .layer_busy(busy), .layer_mac(mac),
        .cyc_total(cyc_total), .cyc_first(cyc_first),
        .layer_busy_cnt(layer_busy_cnt), .layer_mac_cnt(layer_mac_cnt));
endmodule
