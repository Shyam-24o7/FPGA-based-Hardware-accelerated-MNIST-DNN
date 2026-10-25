// =============================================================================
// tb_dot_packed : checks the two-MACs-per-DSP packing against plain integer
// math, including the worst-case corners that stress the 18-bit low field
// (every weight +-127, every activation 127) and random vectors.
// =============================================================================
`timescale 1ns/1ps

module tb_dot_packed;
    localparam int N = 144;          // conv2: 9 taps x 16 channels
    localparam int TRIALS = 20000;
    localparam int LAT = 13;         // 8-term systolic chunks, 18 chunks (two-level tree)

    logic clk = 0;
    always #1 clk = ~clk;

    logic [N*8-1:0] a, w0, w1, a_sk, w0_sk, w1_sk;
    logic signed [31:0] s0, s1;
    term_skew #(.ROWS(1), .NT(N)) u_sa (.clk(clk), .d(a),  .q(a_sk));
    term_skew #(.ROWS(1), .NT(N)) u_s0 (.clk(clk), .d(w0), .q(w0_sk));
    term_skew #(.ROWS(1), .NT(N)) u_s1 (.clk(clk), .d(w1), .q(w1_sk));
    dot_packed #(.N(N), .PACK(1), .LAT(LAT)) dut (.clk(clk), .a(a_sk), .w0(w0_sk), .w1(w1_sk),
                                                 .s0(s0), .s1(s1));

    int exp0 [$], exp1 [$];
    int errors = 0, checked = 0;

    task automatic drive(input int mode);
        int e0 = 0, e1 = 0;
        for (int i = 0; i < N; i++) begin
            int av, v0, v1;
            case (mode)
                0: begin av = 127; v0 =  127; v1 =  127; end
                1: begin av = 127; v0 = -127; v1 = -127; end
                2: begin av = 127; v0 =  127; v1 = -127; end
                3: begin av = 127; v0 = -127; v1 =  127; end
                default: begin
                    av = $urandom_range(0, 127);
                    v0 = int'($urandom_range(0, 254)) - 127;
                    v1 = int'($urandom_range(0, 254)) - 127;
                end
            endcase
            a[i*8 +: 8]  = 8'(av);
            w0[i*8 +: 8] = 8'(v0);
            w1[i*8 +: 8] = 8'(v1);
            e0 += v0 * av;
            e1 += v1 * av;
        end
        exp0.push_back(e0);
        exp1.push_back(e1);
    endtask

    initial begin
        for (int t = 0; t < TRIALS; t++) begin
            drive(t < 4 ? t : 4);
            @(posedge clk);
            #0.1;
            if (t >= LAT - 1) check();
        end
        repeat (LAT - 1) begin @(posedge clk); #0.1; check(); end
        $display("dot_packed N=%0d: %0d vectors, %0d errors", N, checked, errors);
        if (errors) $fatal(1, "FAILED");
        $display("PASSED");
        $finish;
    end

    task automatic check();
        int e0 = exp0.pop_front(), e1 = exp1.pop_front();
        checked++;
        if (s0 !== e0 || s1 !== e1) begin
            errors++;
            if (errors < 5) $display("mismatch: s0 %0d exp %0d, s1 %0d exp %0d", s0, e0, s1, e1);
        end
    endtask
endmodule
