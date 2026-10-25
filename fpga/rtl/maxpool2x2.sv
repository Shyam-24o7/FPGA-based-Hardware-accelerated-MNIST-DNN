// =============================================================================
// maxpool2x2 : streaming 2x2 max pool, stride 2, on C unsigned bytes/pixel.
//
// Fused directly behind the convolution: pooled pixels are produced while
// the conv is still running, using one row buffer of W/2 pixels instead of
// a full feature map (the FPGA side of conv+pool kernel fusion).
//
//   even row : keep the max of each horizontal pair in rowbuf
//   odd row  : combine with rowbuf and emit one pooled pixel per pair
// =============================================================================
`timescale 1ns/1ps

module maxpool2x2 #(
    parameter int H = 28,
    parameter int W = 28,
    parameter int C = 16
)(
    input  logic             clk,
    input  logic             rst_n,
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [C*8-1:0]   s_data,
    output logic             m_valid,
    input  logic             m_ready,
    output logic [C*8-1:0]   m_data
);
    function automatic logic [C*8-1:0] vmax(input logic [C*8-1:0] x, input logic [C*8-1:0] y);
        for (int i = 0; i < C; i++)
            vmax[i*8 +: 8] = (x[i*8 +: 8] > y[i*8 +: 8]) ? x[i*8 +: 8] : y[i*8 +: 8];
    endfunction

    logic [C*8-1:0] rowbuf [W/2];
    logic [C*8-1:0] hold;
    logic [$clog2(H+1)-1:0] r;
    logic [$clog2(W+1)-1:0] c;

    wire accept = s_valid && s_ready;
    assign s_ready = !m_valid || m_ready;

    always_ff @(posedge clk) begin
        if (accept) begin
            if (!r[0]) begin
                if (!c[0]) hold <= s_data;
                else       rowbuf[c >> 1] <= vmax(hold, s_data);
            end else begin
                if (!c[0]) hold   <= vmax(rowbuf[c >> 1], s_data);
                else       m_data <= vmax(hold, s_data);
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r       <= '0;
            c       <= '0;
            m_valid <= 1'b0;
        end else begin
            if (m_valid && m_ready) m_valid <= 1'b0;
            if (accept) begin
                if (r[0] && c[0]) m_valid <= 1'b1;
                if (c == W - 1) begin
                    c <= '0;
                    r <= (r == H - 1) ? '0 : r + 1'b1;
                end else begin
                    c <= c + 1'b1;
                end
            end
        end
    end
endmodule
