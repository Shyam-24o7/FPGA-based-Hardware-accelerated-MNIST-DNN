# Vivado implementation results (KV260, XCK26)

Vivado 2026.1, part `xck26-sfvc784-2LV-c`, out-of-context, 200 MHz clock constraint
(`create_clock -period 5.000`), `synth_design -keep_equivalent_registers`, then
`opt_design`, `place_design`, `phys_opt_design`, `route_design`. All numbers are
post-route. Power is Vivado's vectorless estimate at 200 MHz, not a board measurement.

Throughput and latency come from the bit-exact XSim runs in this folder
(`sim_*.txt`, no stalls), converted at 200 MHz.

## Final design points

| Design | B | DSP48E2 | CLB LUTs | FFs | BRAM | WNS / WHS (ns) | Power | Cycles/image | Throughput | Latency | Energy/image |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DNN latency (`dnn`) | 1 | 513 (41 %) | 13 090 (11 %) | 23 659 | 87.5 | **+0.173** / +0.025 | 1.84 W | 402 | 497 k img/s | 687 cyc = **3.44 µs** | 3.7 µJ |
| DNN throughput (`dnn_tp`) | 3 | 1 129 (90 %) | 23 971 (20 %) | 25 765 | 81 | **+0.013** / +0.031 | 3.03 W | 146 | **1.37 M img/s** | 848 cyc = 4.24 µs | **2.2 µJ** |
| CNN latency (`cnn`) | 1 | 897 (72 %) | 23 753 (20 %) | 33 284 | 30.5 | **+0.218** / +0.032 | 2.13 W | 918 | 218 k img/s | 1 461 cyc = **7.30 µs** | **9.8 µJ** |
| CNN throughput (`cnn_tp`) | 4 | 1 217 (98 %) | 92 753 (79 %) | 72 850 | 40 | **+0.063** / +0.034 | 4.62 W | 479 | **418 k img/s** | 3 526 cyc = 17.6 µs | 11.1 µJ |

All four meet 200 MHz with zero failing setup and hold endpoints.
`cnn_tp` builds conv1, fc1 and fc2 from LUT multipliers so that conv2 (81 % of the
CNN's MACs) gets the DSPs.

GPU reference (RTX 4060 Laptop, CUDA INT8, batch 4096, NVML): DNN 2.5 µJ/image at
52.5 W, CNN 15.2 µJ/image at 59.2 W.

## How the designs got here

| Step | DNN latency point | CNN latency point |
|---|---|---|
| v2 as first written | 609 DSP, **WNS −3.78 ns** (≈114 MHz) | 1 001 DSP, WNS −3.53 ns (synthesis) |
| requant in 1 DSP (was 3) | 513 DSP | 953 DSP |
| systolic `dot_packed` (registered DSP cascade) | WNS −1.62 ns, only in `argmax` | WNS +0.089 ns |
| pipelined `argmax` | **WNS +0.173 ns** | — |
| partial chunks without zero-adding DSPs | — | 897 DSP, **WNS +0.218 ns** |

Superseded throughput attempt: `cnn_tp` with B=3 and every layer in DSPs closed at
+0.134 ns with 1 165 DSPs (93 %) and 2.64 W, but was DSP-bound at about 1.5× the latency
point. Moving the small layers to LUT multipliers allowed B=4 (1.92×).
