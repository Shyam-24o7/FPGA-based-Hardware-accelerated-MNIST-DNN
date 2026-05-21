// =============================================================================
// Module   : argmax_unit
// Project  : MNIST Neural Network Accelerator on KV260
//
// Description:
//   Finds the index of the maximum value in a vector of NUM_CLASSES elements.
//   Sequential scan over one element per clock cycle after 'start' is pulsed.
//
//   Input  : 32-bit signed scores from FC2 (one per digit class)
//   Output : 4-bit predicted digit index (0-9), valid after done is asserted
//
//   Latency: NUM_CLASSES + 2 clock cycles
// =============================================================================

`timescale 1ns/1ps

module argmax_unit #(
    parameter int NUM_CLASSES  = 10,
    parameter int DATA_WIDTH   = 32,
    parameter int IDX_WIDTH    = 4    // ceil(log2(10)) = 4
)(
    input  logic                          clk,
    input  logic                          rst_n,

    // Handshake
    input  logic                          start,
    output logic                          done,

    // Input scores (valid at start)
    input  logic signed [DATA_WIDTH-1:0]  scores [0:NUM_CLASSES-1],

    // Predicted digit
    output logic        [IDX_WIDTH-1:0]   predicted_digit
);

    localparam int CNT_W = $clog2(NUM_CLASSES + 1);

    typedef enum logic [1:0] {
        S_IDLE = 2'd0,
        S_SCAN = 2'd1,
        S_DONE = 2'd2
    } state_t;

    state_t state;

    logic [CNT_W-1:0]            idx;
    logic signed [DATA_WIDTH-1:0] max_val;
    logic [IDX_WIDTH-1:0]         max_idx;

    // Latch scores locally so input can change
    logic signed [DATA_WIDTH-1:0] score_latch [0:NUM_CLASSES-1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= S_IDLE;
            idx             <= '0;
            max_val         <= '0;
            max_idx         <= '0;
            predicted_digit <= '0;
            done            <= 1'b0;
        end else begin
            done <= 1'b0;  // default

            case (state)
                // ---------------------------------------------------------
                S_IDLE: begin
                    if (start) begin
                        for (int i = 0; i < NUM_CLASSES; i++)
                            score_latch[i] <= scores[i];
                        // Seed with first element
                        max_val <= scores[0];
                        max_idx <= '0;
                        idx     <= 1;           // start comparing from index 1
                        state   <= S_SCAN;
                    end
                end

                // ---------------------------------------------------------
                S_SCAN: begin
                    if (score_latch[idx] > max_val) begin
                        max_val <= score_latch[idx];
                        max_idx <= idx[IDX_WIDTH-1:0];
                    end
                    if (idx == NUM_CLASSES - 1) begin
                        state <= S_DONE;
                    end else begin
                        idx <= idx + 1'b1;
                    end
                end

                // ---------------------------------------------------------
                S_DONE: begin
                    predicted_digit <= max_idx;
                    done            <= 1'b1;
                    state           <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
