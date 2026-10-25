// =============================================================================
// requant : INT32 accumulator -> uint7 activation (ReLU fused as clamp at 0).
//
//   y = clamp((acc * M + 2^(sh-1)) >>> sh, 0, 127)
//
// Bit-exact with golden.requant(). M is a 15-bit multiplier in [2^14, 2^15)
// and sh a per-channel shift.
//
// One DSP48E2 per lane: the accumulator is used as a 27-bit value (the A
// port) and M as an 18-bit one (B port), and the rounding constant enters on
// the C port, so multiply and round are a single A*B+C. This is exact because
// every layer's accumulator is below 2^26 in magnitude: export.py checks the
// worst case sum(|w|)*127 + |bias| for every layer (largest today: 2^23.4).
// A full 32x16 multiply would take two cascaded DSPs plus a third for the add.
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
    logic signed [26:0] a_r;
    logic signed [17:0] m_r;
    logic signed [47:0] rnd_r;
    logic [7:0]         sh_r, sh_r2;
    (* use_dsp = "yes" *) logic signed [47:0] prod;

    always_ff @(posedge clk) begin
        // Stage 1: DSP input registers (A, B, C)
        a_r   <= acc[26:0];
        m_r   <= {2'b00, m};
        rnd_r <= 48'sd1 <<< (sh - 8'd1);
        sh_r  <= sh;
        // Stage 2: multiply and round in one DSP (P = A*B + C)
        prod  <= a_r * m_r + rnd_r;
        sh_r2 <= sh_r;
        // Stage 3: shift and saturate to [0, 127]
        if ((prod >>> sh_r2) < 0)
            y <= 8'd0;
        else if ((prod >>> sh_r2) > 127)
            y <= 8'd127;
        else
            y <= 8'(prod >>> sh_r2);
    end
endmodule
