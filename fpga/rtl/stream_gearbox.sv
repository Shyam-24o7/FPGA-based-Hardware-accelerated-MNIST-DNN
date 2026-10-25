// =============================================================================
// stream_gearbox : valid/ready width converter between IN_N and OUT_N bytes.
//
// One of IN_N, OUT_N must be a multiple of the other. Element 0 is in the
// least significant byte on both sides, so ordering is preserved.
//
// LANES independent byte streams (one per image, B images in lockstep) are
// converted side by side with one shared control path; lane l occupies
// bytes [l*IN_N +: IN_N] on the input and [l*OUT_N +: OUT_N] on the output.
// =============================================================================
`timescale 1ns/1ps

module stream_gearbox #(
    parameter int IN_N  = 8,
    parameter int OUT_N = 8,
    parameter int LANES = 1
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     s_valid,
    output logic                     s_ready,
    input  logic [LANES*IN_N*8-1:0]  s_data,
    output logic                     m_valid,
    input  logic                     m_ready,
    output logic [LANES*OUT_N*8-1:0] m_data
);
    generate
        if (IN_N == OUT_N) begin : g_pass
            assign m_valid = s_valid;
            assign s_ready = m_ready;
            assign m_data  = s_data;

        end else if (OUT_N > IN_N) begin : g_up
            // Collect K narrow beats into one wide beat.
            localparam int K = OUT_N / IN_N;
            logic [LANES*OUT_N*8-1:0] buf_r;
            logic [$clog2(K+1)-1:0]   cnt;
            logic                     out_v;
            wire  accept = s_valid && s_ready;
            assign s_ready = !(out_v && !m_ready);
            assign m_valid = out_v;
            assign m_data  = buf_r;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    cnt   <= '0;
                    out_v <= 1'b0;
                    buf_r <= '0;
                end else begin
                    if (out_v && m_ready) out_v <= 1'b0;
                    if (accept) begin
                        for (int l = 0; l < LANES; l++)
                            buf_r[l*OUT_N*8 +: OUT_N*8] <= {s_data[l*IN_N*8 +: IN_N*8],
                                                            buf_r[l*OUT_N*8 + IN_N*8 +: (OUT_N-IN_N)*8]};
                        if (cnt == K - 1) begin
                            cnt   <= '0;
                            out_v <= 1'b1;
                        end else begin
                            cnt <= cnt + 1'b1;
                        end
                    end
                end
            end

        end else begin : g_down
            // Split one wide beat into K narrow beats.
            localparam int K = IN_N / OUT_N;
            logic [LANES*IN_N*8-1:0] word;
            logic [$clog2(K+1)-1:0]  idx;
            logic                    have;
            assign m_valid = have;
            for (genvar l = 0; l < LANES; l++) begin : g_lane
                assign m_data[l*OUT_N*8 +: OUT_N*8] = word[l*IN_N*8 +: OUT_N*8];
            end
            assign s_ready = !have || (m_ready && idx == K - 1);
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    have <= 1'b0;
                    idx  <= '0;
                    word <= '0;
                end else if (s_valid && s_ready) begin
                    word <= s_data;
                    have <= 1'b1;
                    idx  <= '0;
                end else if (have && m_ready) begin
                    if (idx == K - 1) begin
                        have <= 1'b0;
                    end else begin
                        for (int l = 0; l < LANES; l++)
                            word[l*IN_N*8 +: IN_N*8] <= word[l*IN_N*8 +: IN_N*8] >> (OUT_N * 8);
                        idx <= idx + 1'b1;
                    end
                end
            end
        end
    endgenerate
endmodule
