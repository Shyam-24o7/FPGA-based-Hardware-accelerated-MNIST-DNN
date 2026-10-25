// =============================================================================
// term_skew : input skew for the systolic dot products in dot_packed.
//
// The operand bus holds ROWS rows of NT byte terms (row r, term t at byte
// r*NT + t). Term t is delayed by (t % CHUNK) cycles, so that inside each
// CHUNK-long DSP cascade, slice k receives its operands exactly when the
// partial sum of slices 0..k-1 arrives.
//
// One skew serves every consumer of the same operand: the weight word is
// skewed once per layer and shared by all image lanes, each activation
// vector once per lane and shared by all output pairs. Without a reset the
// delay lines map to SRL shift registers (LUTs, which these designs barely
// use), not flip-flops.
// =============================================================================
`timescale 1ns/1ps

module term_skew #(
    parameter int ROWS  = 1,
    parameter int NT    = 8,
    parameter int CHUNK = 8
)(
    input  logic                 clk,
    input  logic [ROWS*NT*8-1:0] d,
    output logic [ROWS*NT*8-1:0] q
);
    for (genvar t = 0; t < NT; t++) begin : g_term
        localparam int D = t % CHUNK;
        if (D == 0) begin : g_now
            for (genvar r = 0; r < ROWS; r++) begin : g_row
                assign q[(r*NT + t)*8 +: 8] = d[(r*NT + t)*8 +: 8];
            end
        end else begin : g_dly
            logic [ROWS*8-1:0] sr [D];
            always_ff @(posedge clk) begin
                for (int r = 0; r < ROWS; r++) sr[0][r*8 +: 8] <= d[(r*NT + t)*8 +: 8];
                for (int s = 1; s < D; s++) sr[s] <= sr[s-1];
            end
            for (genvar r = 0; r < ROWS; r++) begin : g_row
                assign q[(r*NT + t)*8 +: 8] = sr[D-1][r*8 +: 8];
            end
        end
    end
endmodule
