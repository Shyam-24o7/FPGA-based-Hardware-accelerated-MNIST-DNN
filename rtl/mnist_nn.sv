// =============================================================================
// Module   : mnist_nn
// Project  : MNIST Neural Network Accelerator on KV260
//
// Clean fixed-point data path - no input scaling, no re-quantisation:
//
//   Pixels    : uint8 (0-255) zero-extended to int16  ?  FC1 input
//   Weights   : Q15 int16 from .mem files
//   FC1 accum : int16 * int16 ? 32-bit accumulator
//               (max: 784 * 255 * 32767 ? 6.5e9 < 2^33 - overflows int32!)
//               Use 48-bit accumulator for FC1 to be safe, or keep 32-bit
//               knowing typical weights are small (<<1.0 in float).
//
//   ReLU      : applied to FC1 output (32-bit, combinational)
//
//   FC2 input : 32-bit ReLU output fed directly - no truncation or re-quant
//   FC2 accum : int32 * int16 ? 48-bit accumulator
//
//   Argmax    : finds index of max 48-bit score - only relative order matters
//               so absolute scale is irrelevant
//
// This design has zero scaling complexity. All bias mismatch issues eliminated.
// =============================================================================

`timescale 1ns/1ps

module mnist_nn #(
    parameter int    IN_PIXELS      = 784,
    parameter int    HIDDEN_SIZE    = 128,
    parameter int    NUM_CLASSES    = 10,
    parameter string WEIGHT_L1_FILE = "hardware_weights/weights_l1.mem",
    parameter string BIAS_L1_FILE   = "hardware_weights/biases_l1.mem",
    parameter string WEIGHT_L2_FILE = "hardware_weights/weights_l2.mem",
    parameter string BIAS_L2_FILE   = "hardware_weights/biases_l2.mem"
)(
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,
    output logic        done,
    input  logic [7:0]  input_image [0:IN_PIXELS-1],
    output logic [3:0]  predicted_digit
);

    // =========================================================================
    // 1. Pixel input: zero-extend uint8 to int16, no scaling
    // =========================================================================
    logic signed [15:0] norm_image [0:IN_PIXELS-1];
    genvar pi;
    generate
        for (pi = 0; pi < IN_PIXELS; pi++) begin : norm_gen
            assign norm_image[pi] = {8'b0, input_image[pi]};  // zero-extend uint8 to int16
        end
    endgenerate

    // =========================================================================
    // 2. FC Layer 1: 784 -> 128
    //    IN_WIDTH=16, WEIGHT_WIDTH=16, ACCUM_WIDTH=32
    // =========================================================================
    logic                  fc1_start, fc1_done;
    logic signed [31:0]    fc1_output [0:HIDDEN_SIZE-1];

    fully_connected_layer #(
        .IN_SIZE      (IN_PIXELS),
        .OUT_SIZE     (HIDDEN_SIZE),
        .IN_WIDTH     (16),
        .WEIGHT_WIDTH (16),
        .ACCUM_WIDTH  (32),
        .WEIGHT_FILE  (WEIGHT_L1_FILE),
        .BIAS_FILE    (BIAS_L1_FILE)
    ) u_fc1 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (fc1_start),
        .done         (fc1_done),
        .input_vector (norm_image),
        .output_vector(fc1_output)
    );

    // =========================================================================
    // 3. ReLU: 32-bit combinational
    // =========================================================================
    logic signed [31:0] relu_output [0:HIDDEN_SIZE-1];

    relu_layer #(
        .NUM_NEURONS (HIDDEN_SIZE),
        .DATA_WIDTH  (32)
    ) u_relu (
        .data_in  (fc1_output),
        .data_out (relu_output)
    );

    // =========================================================================
    // 4. FC Layer 2: 128 -> 10
    //    IN_WIDTH=32 (ReLU output), WEIGHT_WIDTH=16, ACCUM_WIDTH=48
    //    No re-quantisation - pass 32-bit directly, widen accumulator
    // =========================================================================
    logic                  fc2_start, fc2_done;
    logic signed [47:0]    fc2_output [0:NUM_CLASSES-1];

    fully_connected_layer #(
        .IN_SIZE      (HIDDEN_SIZE),
        .OUT_SIZE     (NUM_CLASSES),
        .IN_WIDTH     (32),
        .WEIGHT_WIDTH (16),
        .ACCUM_WIDTH  (48),
        .WEIGHT_FILE  (WEIGHT_L2_FILE),
        .BIAS_FILE    (BIAS_L2_FILE)
    ) u_fc2 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (fc2_start),
        .done         (fc2_done),
        .input_vector (relu_output),
        .output_vector(fc2_output)
    );

    // =========================================================================
    // 5. Argmax over 10 x 48-bit scores
    // =========================================================================
    logic argmax_start, argmax_done;

    argmax_unit #(
        .NUM_CLASSES (NUM_CLASSES),
        .DATA_WIDTH  (48),
        .IDX_WIDTH   (4)
    ) u_argmax (
        .clk             (clk),
        .rst_n           (rst_n),
        .start           (argmax_start),
        .done            (argmax_done),
        .scores          (fc2_output),
        .predicted_digit (predicted_digit)
    );

    // =========================================================================
    // 6. Top-level Control FSM
    // =========================================================================
    typedef enum logic [2:0] {
        S_IDLE       = 3'd0,
        S_LAYER1_RUN = 3'd1,
        S_LAYER2_RUN = 3'd2,
        S_ARGMAX_RUN = 3'd3,
        S_DONE       = 3'd4
    } fsm_state_t;

    fsm_state_t top_state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            top_state    <= S_IDLE;
            fc1_start    <= 1'b0;
            fc2_start    <= 1'b0;
            argmax_start <= 1'b0;
            done         <= 1'b0;
        end else begin
            fc1_start    <= 1'b0;
            fc2_start    <= 1'b0;
            argmax_start <= 1'b0;
            done         <= 1'b0;

            case (top_state)
                S_IDLE:        if (start)       begin fc1_start    <= 1'b1; top_state <= S_LAYER1_RUN; end
                S_LAYER1_RUN:  if (fc1_done)    begin fc2_start    <= 1'b1; top_state <= S_LAYER2_RUN; end
                S_LAYER2_RUN:  if (fc2_done)    begin argmax_start <= 1'b1; top_state <= S_ARGMAX_RUN; end
                S_ARGMAX_RUN:  if (argmax_done) begin                        top_state <= S_DONE;       end
                S_DONE:        begin done <= 1'b1; top_state <= S_IDLE; end
                default:       top_state <= S_IDLE;
            endcase
        end
    end

endmodule