// =============================================================================
// stream_fifo : valid/ready elastic buffer.
//
// Used between pooling and the next conv. A pool emits only on odd rows,
// so without slack the downstream conv starves for a row and then stalls
// the upstream conv; one pooled row of buffering decouples the two.
// =============================================================================
`timescale 1ns/1ps

module stream_fifo #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 16
)(
    input  logic             clk,
    input  logic             rst_n,
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [WIDTH-1:0] s_data,
    output logic             m_valid,
    input  logic             m_ready,
    output logic [WIDTH-1:0] m_data
);
    logic empty, full;
    sync_fifo #(.WIDTH(WIDTH), .DEPTH(DEPTH)) u_fifo (
        .clk(clk), .rst_n(rst_n),
        .wr_en(s_valid), .wr_data(s_data),
        .rd_en(m_ready), .rd_data(m_data),
        .empty(empty), .full(full), .count());
    assign s_ready = !full;
    assign m_valid = !empty;
endmodule
