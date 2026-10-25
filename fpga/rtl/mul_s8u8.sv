// =============================================================================
// mul_s8u8 : registered signed-int8 x unsigned-8-bit multiply.
//
// USE_DSP = 1 maps it to a DSP48E2, 0 forces LUT logic. Used by dot_packed's
// unpacked modes, so a layer can move its multiplies into the fabric when the
// DSPs are better spent elsewhere (the CNN throughput point is DSP-bound,
// while its LUTs are mostly unused).
// =============================================================================
`timescale 1ns/1ps

module mul_s8u8 #(
    parameter int USE_DSP = 1
)(
    input  logic               clk,
    input  logic signed [7:0]  w,
    input  logic        [7:0]  a,
    output logic signed [15:0] p
);
    generate
        if (USE_DSP) begin : g_dsp
            (* use_dsp = "yes" *) logic signed [15:0] r;
            always_ff @(posedge clk) r <= w * $signed({1'b0, a});
            assign p = r;
        end else begin : g_lut
            (* use_dsp = "no" *) logic signed [15:0] r;
            always_ff @(posedge clk) r <= w * $signed({1'b0, a});
            assign p = r;
        end
    endgenerate
endmodule
