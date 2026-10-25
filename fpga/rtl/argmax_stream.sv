// =============================================================================
// argmax_stream : prediction from a stream of int32 logits, P per beat.
// Ties resolve to the lowest index, matching numpy.argmax.
//
// LANES images in lockstep: lane l uses s_data[l*P*32 +: P*32] and returns
// m_class[l*4 +: 4] and m_logits[l*N*32 +: N*32].
//
// Pipelined for 200 MHz (a 10-way compare chain in one cycle was the critical
// path once the dot products were pipelined):
//   stage 1  register the beat
//   stage 2  best of each group of up to 4 logits (two compare levels)
//   stage 3  best of the groups, merged with the best of earlier beats
// The whole pipeline advances together and stalls while a result waits for
// m_ready, so s_ready = !m_valid || m_ready as before.
// =============================================================================
`timescale 1ns/1ps

module argmax_stream #(
    parameter int N     = 10,
    parameter int P     = 10,
    parameter int LANES = 1
)(
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    s_valid,
    output logic                    s_ready,
    input  logic [LANES*P*32-1:0]   s_data,
    output logic                    m_valid,
    input  logic                    m_ready,
    output logic [LANES*4-1:0]      m_class,
    output logic [LANES*N*32-1:0]   m_logits
);
    localparam int NB = N / P;              // beats per image
    localparam int NG = (P + 3) / 4;        // compare groups per beat
    localparam int BW = (NB > 1) ? $clog2(NB) : 1;

    initial begin
        if (NG > 3 || N % P != 0) $fatal(1, "argmax_stream: needs P <= 12 and N %% P == 0");
    end

    wire en = !m_valid || m_ready;
    assign s_ready = en;

    // Index-tagged candidate; the earlier (lower-index) one wins ties
    typedef struct packed {
        logic signed [31:0] v;
        logic [3:0]         i;
    } cand_t;

    function automatic cand_t pick(input cand_t a, input cand_t b);
        return (b.v > a.v) ? b : a;
    endfunction

    // stage 1: the beat
    logic                  v1;
    logic [BW-1:0]         beat1, beat_in;
    logic [LANES*P*32-1:0] d1;
    // stage 2: group winners
    logic                  v2;
    logic [BW-1:0]         beat2;
    logic [LANES*P*32-1:0] d2;
    cand_t                 grp [LANES][NG];
    // stage 3: best so far across the beats of an image
    cand_t                 best [LANES];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1      <= 1'b0;
            v2      <= 1'b0;
            beat_in <= '0;
            m_valid <= 1'b0;
        end else if (en) begin
            v1 <= s_valid;
            if (s_valid) beat_in <= (NB == 1 || beat_in == BW'(NB - 1)) ? '0 : beat_in + 1'b1;
            v2 <= v1;
            m_valid <= v2 && (beat2 == BW'(NB - 1));
        end
    end

    always_ff @(posedge clk) begin
        if (en) begin
            d1    <= s_data;
            beat1 <= beat_in;
            d2    <= d1;
            beat2 <= beat1;
            for (int l = 0; l < LANES; l++) begin
                // stage 2: best of each group of up to 4 (lower index first)
                for (int g = 0; g < NG; g++) begin
                    cand_t e [4];
                    int    n;
                    n = (P - 4*g < 4) ? P - 4*g : 4;
                    for (int k = 0; k < 4; k++) begin
                        e[k].v = (k < n) ? $signed(d1[(l*P + 4*g + k)*32 +: 32]) : '0;
                        e[k].i = 4'(beat1 * P + 4*g + k);
                    end
                    case (n)            // a two-level tree; left operand = lower index
                        1:       grp[l][g] <= e[0];
                        2:       grp[l][g] <= pick(e[0], e[1]);
                        3:       grp[l][g] <= pick(pick(e[0], e[1]), e[2]);
                        default: grp[l][g] <= pick(pick(e[0], e[1]), pick(e[2], e[3]));
                    endcase
                end
                // stage 3: best of the groups, merged with earlier beats
                if (v2) begin
                    cand_t c;
                    // NG <= 3 for P <= 10: at most two compare levels
                    if (NG == 1)      c = grp[l][0];
                    else if (NG == 2) c = pick(grp[l][0], grp[l][1]);
                    else              c = pick(pick(grp[l][0], grp[l][1]), grp[l][NG-1]);
                    if (beat2 != '0) c = pick(best[l], c);
                    best[l] <= c;
                    m_logits[l*N*32 + beat2*P*32 +: P*32] <= d2[l*P*32 +: P*32];
                    if (beat2 == BW'(NB - 1)) m_class[l*4 +: 4] <= c.i;
                end
            end
        end
    end
endmodule
