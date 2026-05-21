// =============================================================================
// Module   : relu_layer
// Project  : MNIST Neural Network Accelerator on KV260
//
// Description:
//   Combinational ReLU activation applied element-wise to a vector.
//   output[i] = max(0, input[i])
//
//   Parameterised by NUM_NEURONS (default 128 for hidden layer).
//   Each element is a 32-bit signed accumulator value from the FC layer.
//   Pure combinational – no clock needed.
// =============================================================================

`timescale 1ns/1ps

module relu_layer #(
    parameter int NUM_NEURONS = 128,
    parameter int DATA_WIDTH  = 32
)(
    input  logic signed [DATA_WIDTH-1:0] data_in  [0:NUM_NEURONS-1],
    output logic signed [DATA_WIDTH-1:0] data_out [0:NUM_NEURONS-1]
);

    genvar i;
    generate
        for (i = 0; i < NUM_NEURONS; i++) begin : relu_gen
            assign data_out[i] = (data_in[i] < 0) ? '0 : data_in[i];
        end
    endgenerate

endmodule
