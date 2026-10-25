// =============================================================================
// argmax_stream : prediction from a stream of int32 logits, P per beat.
// Ties resolve to the lowest index, matching numpy.argmax.
// =============================================================================
`timescale 1ns/1ps

module argmax_stream #(
    parameter int N = 10,
    parameter int P = 10
)(
    input  logic             clk,
    input  logic             rst_n,
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [P*32-1:0]  s_data,
    output logic             m_valid,
    input  logic             m_ready,
    output logic [3:0]       m_class,
    output logic [N*32-1:0]  m_logits
);
    localparam int NB = N / P;

    logic [$clog2(NB+1)-1:0] beat;
    logic signed [31:0]      best_v;
    logic [3:0]              best_i;

    assign s_ready = !m_valid || m_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            beat    <= '0;
            m_valid <= 1'b0;
            best_v  <= '0;
            best_i  <= '0;
        end else begin
            if (m_valid && m_ready) m_valid <= 1'b0;
            if (s_valid && s_ready) begin
                logic signed [31:0] bv;
                logic [3:0]         bi;
                bv = (beat == 0) ? $signed(s_data[31:0]) : best_v;
                bi = (beat == 0) ? 4'd0 : best_i;
                for (int i = 0; i < P; i++) begin
                    if ($signed(s_data[i*32 +: 32]) > bv) begin
                        bv = $signed(s_data[i*32 +: 32]);
                        bi = 4'(beat * P + i);
                    end
                end
                m_logits[beat*P*32 +: P*32] <= s_data;
                if (beat == NB - 1) begin
                    beat    <= '0;
                    m_class <= bi;
                    m_valid <= 1'b1;
                end else begin
                    beat   <= beat + 1'b1;
                    best_v <= bv;
                    best_i <= bi;
                end
            end
        end
    end
endmodule
