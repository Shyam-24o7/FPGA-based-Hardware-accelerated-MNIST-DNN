// =============================================================================
// adder_tree : balanced combinational reduction of N signed IW-bit values.
//
// Recursive split keeps the depth at ceil(log2(N)) adders instead of the
// N-1 deep chain a plain for-loop sum would synthesise to.
// =============================================================================
`timescale 1ns/1ps

module adder_tree #(
    parameter int N  = 8,
    parameter int IW = 16,
    parameter int OW = IW + $clog2(N)
)(
    input  logic [N*IW-1:0]  in,
    output logic signed [OW-1:0] sum
);
    generate
        if (N == 1) begin : g_leaf
            assign sum = $signed(in[IW-1:0]);
        end else begin : g_split
            localparam int NL = N / 2;
            localparam int NR = N - NL;
            logic signed [OW-1:0] sum_l, sum_r;
            adder_tree #(.N(NL), .IW(IW), .OW(OW)) u_l (.in(in[NL*IW-1:0]),    .sum(sum_l));
            adder_tree #(.N(NR), .IW(IW), .OW(OW)) u_r (.in(in[N*IW-1:NL*IW]), .sum(sum_r));
            assign sum = sum_l + sum_r;
        end
    endgenerate
endmodule
