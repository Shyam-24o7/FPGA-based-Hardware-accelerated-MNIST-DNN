// =============================================================================
// Module   : fully_connected_layer
// Project  : MNIST Neural Network Accelerator on KV260
//
// Generic fully-connected layer. y = W*x + b
//
// Parameters:
//   IN_SIZE      : number of input neurons
//   OUT_SIZE     : number of output neurons
//   IN_WIDTH     : width of each input element  (16 for FC1, 32 for FC2)
//   WEIGHT_WIDTH : weight/bias ROM width         (always 16, Q15)
//   ACCUM_WIDTH  : accumulator width             (32 for FC1, 48 for FC2)
//
// No input scaling, no re-quantisation needed.
// Argmax operates on raw scores so absolute scale doesn't matter.
//
// BRAM latency fixes:
//   - w_addr driven combinationally from in_cnt (1-cycle ahead of mac_en)
//   - in_cnt_d registered to align input_vector read with w_data
//   - S_BIAS_WAIT state absorbs 1-cycle bias BRAM latency
// =============================================================================

`timescale 1ns/1ps

module fully_connected_layer #(
    parameter int    IN_SIZE      = 784,
    parameter int    OUT_SIZE     = 128,
    parameter int    IN_WIDTH     = 16,
    parameter int    WEIGHT_WIDTH = 16,
    parameter int    ACCUM_WIDTH  = 32,
    parameter string WEIGHT_FILE  = "",
    parameter string BIAS_FILE    = ""
)(
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            start,
    output logic                            done,
    input  logic signed [IN_WIDTH-1:0]      input_vector  [0:IN_SIZE-1],
    output logic signed [ACCUM_WIDTH-1:0]   output_vector [0:OUT_SIZE-1]
);

    localparam int WEIGHT_DEPTH = IN_SIZE * OUT_SIZE;
    localparam int BIAS_DEPTH   = OUT_SIZE;
    localparam int W_ADDR_W     = $clog2(WEIGHT_DEPTH);
    localparam int B_ADDR_W     = $clog2(BIAS_DEPTH);
    localparam int OUT_CNT_W    = $clog2(OUT_SIZE + 1);
    localparam int IN_CNT_W     = $clog2(IN_SIZE  + 1);

    // -------------------------------------------------------------------------
    // Weight ROM - 16-bit Q15, registered output
    // -------------------------------------------------------------------------
    logic signed [WEIGHT_WIDTH-1:0] weight_rom [0:WEIGHT_DEPTH-1];
    initial if (WEIGHT_FILE != "") $readmemh(WEIGHT_FILE, weight_rom);

    logic [W_ADDR_W-1:0]             w_addr;
    logic signed [WEIGHT_WIDTH-1:0]  w_data;
    always_ff @(posedge clk) w_data <= weight_rom[w_addr];

    // -------------------------------------------------------------------------
    // Bias ROM - 16-bit Q15, sign-extended to ACCUM_WIDTH, registered output
    // -------------------------------------------------------------------------
    logic signed [WEIGHT_WIDTH-1:0]  bias_rom [0:BIAS_DEPTH-1];
    initial if (BIAS_FILE != "") $readmemh(BIAS_FILE, bias_rom);

    logic [B_ADDR_W-1:0]             b_addr;
    logic signed [WEIGHT_WIDTH-1:0]  b_raw;
    logic signed [ACCUM_WIDTH-1:0]   b_data;
    always_ff @(posedge clk) b_raw <= bias_rom[b_addr];
    assign b_data = ACCUM_WIDTH'(signed'(b_raw));  // sign-extend only, no scaling

    // -------------------------------------------------------------------------
    // Input vector latch
    // -------------------------------------------------------------------------
    logic signed [IN_WIDTH-1:0] in_vec [0:IN_SIZE-1];

    // -------------------------------------------------------------------------
    // Counters
    // -------------------------------------------------------------------------
    logic [OUT_CNT_W-1:0] out_cnt;
    logic [IN_CNT_W-1:0]  in_cnt;
    logic [IN_CNT_W-1:0]  in_cnt_d;  // delayed 1 cycle to align with w_data

    // -------------------------------------------------------------------------
    // FSM
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        S_IDLE      = 3'd0,
        S_BIAS_WAIT = 3'd1,  // absorb 1-cycle bias BRAM latency
        S_LOAD_BIAS = 3'd2,  // load bias into accumulator
        S_MAC       = 3'd3,  // run MAC cycles
        S_SAVE      = 3'd4,
        S_DONE      = 3'd5
    } state_t;
    state_t state;

    // -------------------------------------------------------------------------
    // Inlined MAC
    // Product width = WEIGHT_WIDTH + IN_WIDTH, sign-extended to ACCUM_WIDTH
    // -------------------------------------------------------------------------
    logic signed [ACCUM_WIDTH-1:0]  accumulator;
    logic signed [ACCUM_WIDTH-1:0]  product_ext;
    logic                           mac_load_bias;
    logic                           mac_en;
    logic                           mac_last;
    logic                           last_en_d;
    logic signed [ACCUM_WIDTH-1:0]  mac_result;
    logic                           mac_result_valid;

    always_comb begin
        automatic logic signed [WEIGHT_WIDTH+IN_WIDTH-1:0] raw;
        raw         = w_data * in_vec[in_cnt_d];
        product_ext = ACCUM_WIDTH'(signed'(raw));
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            accumulator      <= '0;
            mac_result       <= '0;
            mac_result_valid <= 1'b0;
            last_en_d        <= 1'b0;
            in_cnt_d         <= '0;
        end else begin
            mac_result_valid <= 1'b0;
            last_en_d        <= (mac_last && mac_en);
            in_cnt_d         <= in_cnt;

            if (mac_load_bias)
                accumulator <= b_data;
            else if (mac_en)
                accumulator <= accumulator + product_ext;

            if (last_en_d) begin
                mac_result       <= accumulator;
                mac_result_valid <= 1'b1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Address assignments - purely combinational
    // -------------------------------------------------------------------------
    assign w_addr = W_ADDR_W'(out_cnt * IN_SIZE + in_cnt);
    assign b_addr = B_ADDR_W'(out_cnt);

    // -------------------------------------------------------------------------
    // FSM
    // -------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            out_cnt       <= '0;
            in_cnt        <= '0;
            done          <= 1'b0;
            mac_load_bias <= 1'b0;
            mac_en        <= 1'b0;
            mac_last      <= 1'b0;
        end else begin
            done          <= 1'b0;
            mac_load_bias <= 1'b0;
            mac_en        <= 1'b0;
            mac_last      <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (int i = 0; i < IN_SIZE; i++) in_vec[i] <= input_vector[i];
                        out_cnt <= '0;
                        in_cnt  <= '0;
                        state   <= S_BIAS_WAIT;
                    end
                end

                S_BIAS_WAIT: begin
                    state <= S_LOAD_BIAS;
                end

                S_LOAD_BIAS: begin
                    mac_load_bias <= 1'b1;
                    in_cnt        <= '0;
                    state         <= S_MAC;
                end

                S_MAC: begin
                    mac_en <= 1'b1;
                    if (in_cnt == IN_SIZE - 1) begin
                        mac_last <= 1'b1;
                        state    <= S_SAVE;
                    end
                    in_cnt <= in_cnt + 1'b1;
                end

                S_SAVE: begin
                    if (mac_result_valid) begin
                        output_vector[out_cnt] <= mac_result;
                        if (out_cnt == OUT_SIZE - 1)
                            state <= S_DONE;
                        else begin
                            out_cnt <= out_cnt + 1'b1;
                            in_cnt  <= '0;
                            state   <= S_BIAS_WAIT;
                        end
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule