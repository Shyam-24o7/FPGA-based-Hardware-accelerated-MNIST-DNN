// =============================================================================
// tb_top : bit-exact system test of dnn_top / cnn_top against golden.py.
//
// Streams N_IMG MNIST test images, compares every logit and the predicted
// class with fpga/mem/{model}_expected.mem, and prints the hardware
// performance counters. Define CNN to test cnn_top, otherwise dnn_top.
// Define STALL for random input gaps and result back-pressure.
// =============================================================================
`timescale 1ns/1ps

module tb_top;
`ifdef CNN
    localparam string MODEL = "cnn";
    localparam int    NL    = 4;
`else
    localparam string MODEL = "dnn";
    localparam int    NL    = 3;
`endif
`ifndef N_IMG
    `define N_IMG 32
`endif
    localparam int N_IMG = `N_IMG;
    localparam int BEATS = 98;

    logic clk = 0, rst_n = 0;
    always #2.5 clk = ~clk;   // 200 MHz

    logic          start = 0;
    logic          running, done;
    logic          s_valid = 0, s_ready;
    logic [63:0]   s_data = '0;
    logic          r_valid, r_ready;
    logic [3:0]    r_class;
    logic [319:0]  r_logits;
    logic [31:0]   cyc_total, cyc_first;
    logic [NL*32-1:0] busy_cnt, mac_cnt;

`ifndef PACK
    `define PACK 1
`endif
`ifdef CNN
    cnn_top #(.PACK(`PACK)) dut (
`else
    dnn_top #(.PACK(`PACK)) dut (
`endif
        .clk(clk), .rst_n(rst_n), .start(start), .num_images(16'(N_IMG)),
        .running(running), .done(done),
        .s_valid(s_valid), .s_ready(s_ready), .s_data(s_data),
        .r_valid(r_valid), .r_ready(r_ready), .r_class(r_class), .r_logits(r_logits),
        .cyc_total(cyc_total), .cyc_first(cyc_first),
        .layer_busy_cnt(busy_cnt), .layer_mac_cnt(mac_cnt));

    localparam int MEM_IMG = 32;  // images in the .mem files (export.py --sim-images)
    logic [63:0] img_mem [MEM_IMG*BEATS];
    logic [31:0] exp_mem [MEM_IMG*11];
    initial begin
        $readmemh({"mem/", MODEL, "_images.mem"}, img_mem);
        $readmemh({"mem/", MODEL, "_expected.mem"}, exp_mem);
    end

    // Random-stall generator (deterministic seed)
    int unsigned lfsr = 32'h1234_5678;
    function automatic bit coin();
        lfsr = lfsr ^ (lfsr << 13);
        lfsr = lfsr ^ (lfsr >> 17);
        lfsr = lfsr ^ (lfsr << 5);
        return lfsr[0];
    endfunction

`ifdef STALL
    always_ff @(posedge clk) r_ready <= coin();
`else
    assign r_ready = 1'b1;
`endif

    // Driver
    int beat = 0;
    always_ff @(posedge clk) begin
        if (running) begin
            if (s_valid && s_ready) beat <= beat + 1;
`ifdef STALL
            if (!s_valid || s_ready) begin
                s_valid <= (beat + (s_valid && s_ready) < N_IMG*BEATS) && coin();
                s_data  <= img_mem[beat + (s_valid && s_ready)];
            end
`else
            s_valid <= (beat + (s_valid && s_ready) < N_IMG*BEATS);
            s_data  <= img_mem[beat + (s_valid && s_ready)];
`endif
        end
    end

    // Checker
    int n_res = 0, n_err = 0, n_correct_class = 0;
    always_ff @(posedge clk) begin
        if (r_valid && r_ready) begin
            automatic bit ok = (r_class == exp_mem[n_res*11][3:0]);
            for (int i = 0; i < 10; i++)
                if (r_logits[i*32 +: 32] !== exp_mem[n_res*11 + 1 + i]) ok = 0;
            if (!ok) begin
                n_err <= n_err + 1;
                $display("MISMATCH image %0d: class %0d (exp %0d)", n_res, r_class, exp_mem[n_res*11][3:0]);
                for (int i = 0; i < 10; i++)
                    $display("  logit[%0d] = %0d exp %0d", i, $signed(r_logits[i*32 +: 32]),
                             $signed(exp_mem[n_res*11 + 1 + i]));
            end
            n_res <= n_res + 1;
        end
    end

    // Watchdog
    int cyc = 0;
    always_ff @(posedge clk) begin
        cyc <= cyc + 1;
        if (cyc > N_IMG * 20000 + 100000) $fatal(1, "TIMEOUT after %0d results", n_res);
    end

    initial begin
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;
        wait (done);
        @(posedge clk);
        $display("------------------------------------------------------------");
        $display("%s_top: %0d images, %0d mismatches (bit-exact vs golden.py)", MODEL, N_IMG, n_err);
        $display("cycles total        : %0d", cyc_total);
        $display("latency (1st image) : %0d cycles = %0.2f us @ 200 MHz", cyc_first, cyc_first / 200.0);
        $display("throughput          : %0.1f cycles/image = %0.0f images/s @ 200 MHz",
                 real'(cyc_total) / N_IMG, 200.0e6 * N_IMG / cyc_total);
        for (int l = 0; l < NL; l++)
            $display("layer %0d: busy %0d cycles, MAC issue %0d cycles (%0.1f%% utilisation)", l,
                     busy_cnt[l*32 +: 32], mac_cnt[l*32 +: 32],
                     100.0 * mac_cnt[l*32 +: 32] / cyc_total);
        $display("------------------------------------------------------------");
        if (n_err != 0) $fatal(1, "FAILED");
        $display("PASSED");
        $finish;
    end
endmodule
