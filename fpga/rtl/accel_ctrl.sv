// =============================================================================
// accel_ctrl : run-control FSM and performance counters for a network top.
//
//   S_IDLE --start--> S_RUN --all results returned--> S_DONE --start--> S_RUN
//
// In S_RUN it admits exactly num_images / B * BEATS input beats (each beat
// carries B images in lockstep; num_images must be a multiple of B), counts
// returned results (B per result beat) and keeps hardware counters, the
// FPGA's equivalent of an Nsight profile:
//   cyc_total         cycles from start to the last result
//   cyc_first         cycles from start to the first result (latency)
//   layer_busy_cnt[l] cycles layer l had work in flight
//   layer_mac_cnt[l]  cycles layer l issued its MAC array (utilisation =
//                     layer_mac_cnt / cyc_total)
// =============================================================================
`timescale 1ns/1ps

module accel_ctrl #(
    parameter int NL    = 3,     // layers with counters
    parameter int BEATS = 98,    // input beats per image group
    parameter int B     = 1      // images per beat (image lanes)
)(
    input  logic             clk,
    input  logic             rst_n,
    input  logic             start,
    input  logic [15:0]      num_images,
    output logic             running,
    output logic             done,
    // input stream gate
    input  logic             ext_valid,
    output logic             ext_ready,
    output logic             pipe_valid,
    input  logic             pipe_ready,
    // result handshake observed
    input  logic             result_fire,
    // per-layer activity
    input  logic [NL-1:0]    layer_busy,
    input  logic [NL-1:0]    layer_mac,
    // counters
    output logic [31:0]      cyc_total,
    output logic [31:0]      cyc_first,
    output logic [NL*32-1:0] layer_busy_cnt,
    output logic [NL*32-1:0] layer_mac_cnt
);
    typedef enum logic [1:0] { S_IDLE, S_RUN, S_DONE } state_t;
    state_t state;

    logic [31:0] beats_in, beats_total;
    logic [15:0] results;
    logic        first_seen;

    wire admit = (state == S_RUN) && (beats_in < beats_total);
    assign pipe_valid = ext_valid && admit;
    assign ext_ready  = pipe_ready && admit;
    assign running    = (state == S_RUN);
    assign done       = (state == S_DONE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= S_IDLE;
            beats_in       <= '0;
            beats_total    <= '0;
            results        <= '0;
            first_seen     <= 1'b0;
            cyc_total      <= '0;
            cyc_first      <= '0;
            layer_busy_cnt <= '0;
            layer_mac_cnt  <= '0;
        end else begin
            case (state)
                S_IDLE, S_DONE: if (start && num_images != 0) begin
                    state          <= S_RUN;
                    beats_in       <= '0;
                    beats_total    <= (num_images / B) * BEATS;
                    results        <= '0;
                    first_seen     <= 1'b0;
                    cyc_total      <= '0;
                    cyc_first      <= '0;
                    layer_busy_cnt <= '0;
                    layer_mac_cnt  <= '0;
                end
                S_RUN: begin
                    cyc_total <= cyc_total + 1;
                    if (!first_seen) cyc_first <= cyc_first + 1;
                    if (pipe_valid && pipe_ready) beats_in <= beats_in + 1;
                    for (int l = 0; l < NL; l++) begin
                        if (layer_busy[l]) layer_busy_cnt[l*32 +: 32] <= layer_busy_cnt[l*32 +: 32] + 1;
                        if (layer_mac[l])  layer_mac_cnt[l*32 +: 32]  <= layer_mac_cnt[l*32 +: 32] + 1;
                    end
                    if (result_fire) begin
                        first_seen <= 1'b1;
                        results    <= results + 16'(B);
                        if (results + 16'(B) == num_images) state <= S_DONE;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
