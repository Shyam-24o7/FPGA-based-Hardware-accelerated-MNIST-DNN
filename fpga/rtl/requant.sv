// =============================================================================
// requant : INT32 accumulator -> uint7 activation (ReLU fused as clamp at 0).
//
//   y = clamp((acc * M + 2^(sh-1)) >>> sh, 0, 127)
//
// Bit-exact with golden.requant(). M is a 15-bit multiplier in [2^14, 2^15)
// and sh a per-channel shift, so this is a 32x16 multiply, a rounding add,
// a barrel shift and a saturate.
//
// Latency: 3 cycles, fully pipelined.
// =============================================================================
`timescale 1ns/1ps

module requant (
    input  logic               clk,
    input  logic signed [31:0] acc,
    input  logic [15:0]        m,
    input  logic [7:0]         sh,
    output logic [7:0]         y
);
    (* use_dsp = "yes" *) logic signed [47:0] prod;
    logic [7:0]         sh_r;
    logic signed [47:0] shifted;

    always_ff @(posedge clk) begin
        // Stage 1: multiply
        prod <= acc * $signed({1'b0, m});
        sh_r <= sh;
        // Stage 2: round and shift
        shifted <= (prod + (48'sd1 <<< (sh_r - 8'd1))) >>> sh_r;
        // Stage 3: saturate to [0, 127]
        if (shifted < 0)
            y <= 8'd0;
        else if (shifted > 127)
            y <= 8'd127;
        else
            y <= shifted[7:0];
    end
endmodule
