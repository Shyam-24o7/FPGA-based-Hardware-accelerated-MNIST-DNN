// Synthesis wrapper: cnn_top with the cnn_tp design point from export.py
`include "cnn_tp_params.svh"
module cnn_tp_top (
    input  logic                clk, rst_n, start,
    input  logic [15:0]         num_images,
    output logic                running, done,
    input  logic                s_valid,
    output logic                s_ready,
    input  logic [`B*64-1:0]    s_data,
    output logic                r_valid,
    input  logic                r_ready,
    output logic [`B*4-1:0]     r_class,
    output logic [`B*320-1:0]   r_logits,
    output logic [31:0]         cyc_total, cyc_first,
    output logic [127:0]          layer_busy_cnt, layer_mac_cnt
);
    cnn_top #(`DUT_PARAMS) u_top (.*);
endmodule
