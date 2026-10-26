// Synthesis wrapper: dnn_top with the dnn_tp design point from export.py
`include "dnn_tp_params.svh"
module dnn_tp_top (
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
    output logic [95:0]          layer_busy_cnt, layer_mac_cnt
);
    dnn_top #(`DUT_PARAMS) u_top (.*);
endmodule
