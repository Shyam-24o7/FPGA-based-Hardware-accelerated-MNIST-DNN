// =============================================================================
// argmax_stream : prediction from a stream of int32 logits, P per beat.
// Ties resolve to the lowest index, matching numpy.argmax.
//
// LANES images in lockstep: lane l uses s_data[l*P*32 +: P*32] and returns
// m_class[l*4 +: 4] and m_logits[l*N*32 +: N*32].
// =============================================================================
`timescale 1ns/1ps

module argmax_stream #(
    parameter int N     = 10,
    parameter int P     = 10,
    parameter int LANES = 1
)(
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    s_valid,
    output logic                    s_ready,
    input  logic [LANES*P*32-1:0]   s_data,
    output logic                    m_valid,
    input  logic                    m_ready,
    output logic [LANES*4-1:0]      m_class,
    output logic [LANES*N*32-1:0]   m_logits
);
    localparam int NB = N / P;

    logic [$clog2(NB+1)-1:0] beat;
    logic signed [31:0]      best_v [LANES];
    logic [3:0]              best_i [LANES];

    assign s_ready = !m_valid || m_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            beat    <= '0;
            m_valid <= 1'b0;
            for (int l = 0; l < LANES; l++) begin
                best_v[l] <= '0;
                best_i[l] <= '0;
            end
        end else begin
            if (m_valid && m_ready) m_valid <= 1'b0;
            if (s_valid && s_ready) begin
                for (int l = 0; l < LANES; l++) begin
                    logic signed [31:0] bv;
                    logic [3:0]         bi;
                    bv = (beat == 0) ? $signed(s_data[l*P*32 +: 32]) : best_v[l];
                    bi = (beat == 0) ? 4'd0 : best_i[l];
                    for (int i = 0; i < P; i++) begin
                        if ($signed(s_data[(l*P + i)*32 +: 32]) > bv) begin
                            bv = $signed(s_data[(l*P + i)*32 +: 32]);
                            bi = 4'(beat * P + i);
                        end
                    end
                    m_logits[l*N*32 + beat*P*32 +: P*32] <= s_data[l*P*32 +: P*32];
                    if (beat == NB - 1) begin
                        m_class[l*4 +: 4] <= bi;
                    end else begin
                        best_v[l] <= bv;
                        best_i[l] <= bi;
                    end
                end
                if (beat == NB - 1) begin
                    beat    <= '0;
                    m_valid <= 1'b1;
                end else begin
                    beat <= beat + 1'b1;
                end
            end
        end
    end
endmodule
