# DNN & CNN Acceleration: FPGA vs CUDA — a comparative study

The same two INT8-quantized MNIST networks, a **DNN** (multilayer perceptron) and a
**CNN**, are accelerated in two completely different ways and compared:

* **FPGA**: a hand-written SystemVerilog dataflow accelerator for the AMD Kria KV260
  (Zynq UltraScale+ XCK26). Every layer has its own FSM-controlled datapath, parallel
  MAC lanes, on-chip weights, and INT8 DSP packing (two multiply-accumulates per DSP slice).
* **GPU**: hand-written CUDA kernels for an NVIDIA RTX 4060 Laptop GPU (Ada, sm_89),
  built up step by step from a naive kernel through memory coalescing, shared-memory
  tiling, register blocking, `__dp4a` INT8 dot products, kernel fusion, warp-shuffle
  reductions and CUDA Graphs. Each step is measured and profiled with Nsight Compute.

Both sides compute **bit-identical integers**: every logit produced by the RTL and by
every CUDA kernel must equal the Python reference model (`model/golden.py`).

"Acceleration" is measured against **baselines** running the same networks:
* a naive single-thread C++ INT8 implementation;
* an optimized C++ INT8 implementation (SIMD + threads; it runs on the laptop CPU and on
  the KV260's own ARM cores);
* FP32 PyTorch on CPU and GPU;
* naive CUDA kernels.

`results/compare.py` turns all measurements into latency and throughput speedup tables.

> Status (Oct 2026)
> * Models trained and quantized: **done**.
> * FPGA RTL: **done, bit-exact in simulation** (Verilator and Vivado XSim; 32 test
>   images per network, with and without random stalls and back-pressure).
> * CUDA: **done, measured on the RTX 4060 Laptop**. All 16 configurations are bit-exact
>   on all 10 000 test images.
> * CPU INT8 and PyTorch baselines: **measured on the laptop** (Ryzen 7 7435HS); the CPU
>   INT8 code is bit-exact on all 10 000 images. The KV260-ARM run is still to be done.
> * Vivado 2026.1 for the XCK26: **all four design points placed, routed and closing
>   timing at 200 MHz** (latency and throughput point per network,
>   [§4.10](#410-vivado-implementation-results)).
> * KV260 board run: **pending** (see [Roadmap](#roadmap)).
>
> FPGA throughput and latency are cycle-accurate simulation counts converted at the
> 200 MHz clock that every design meets post-route. Power is Vivado's estimate until
> the board measurement.
>
> All laptop numbers are the per-row median of three runs (`results/repeat.py`) on AC
> power. Batch-1 GPU timings and multithreaded CPU timings vary by up to 2–3× between
> runs on this laptop; large-batch GPU timings are stable.

---

## Contents

1. [Headline results](#1-headline-results)
2. [Repository layout](#2-repository-layout)
3. [Models and the shared INT8 arithmetic](#3-models-and-the-shared-int8-arithmetic)
4. [FPGA accelerator](#4-fpga-accelerator-in-detail)
5. [CUDA implementation](#5-cuda-implementation-in-detail)
   5.6 [Baselines: CPU and PyTorch](#56-baselines-cpu-and-pytorch)
6. [FPGA ↔ GPU concept map](#6-fpga--gpu-concept-map)
7. [Comparative study methodology](#7-comparative-study-methodology)
8. [How to reproduce](#8-how-to-reproduce)
9. [Roadmap and known limitations](#roadmap)
10. [References](#references)

---

## 1. Headline results

### Accuracy (MNIST test set, 10 000 images)

| Model | Params | FP32 acc. | INT8 acc. | Drop | FP32 size | INT8 size | Reduction |
|---|---|---|---|---|---|---|---|
| DNN 784-256-128-10 | 235 k | 97.95 % | 97.88 % | 0.07 pts | 918 KiB | 232 KiB | **74.7 %** |
| CNN 2×conv + 2×FC | 106 k | 98.99 % | 98.95 % | 0.04 pts | 414 KiB | 104 KiB | **74.8 %** |

The INT8 size includes the INT32 biases and the per-channel multipliers. Source:
`model/out/quant_report.json`.

### FPGA (KV260, every design point closes timing at 200 MHz post-route)

| Design point | Latency (1 image) | Throughput | DSP / LUT | Power (est.) | Bit-exact |
|---|---|---|---|---|---|
| DNN latency (B=1) | 687 cyc = **3.44 µs** | 402 cyc/img = 497 k img/s | 41 % / 11 % | 1.84 W | 32/32 |
| DNN throughput (B=3) | 848 cyc = 4.24 µs | 146 cyc/img = **1.37 M img/s** | 90 % / 20 % | 3.03 W | 30/30 |
| CNN latency (B=1) | 1 461 cyc = **7.30 µs** | 918 cyc/img = 218 k img/s | 72 % / 20 % | 2.13 W | 32/32 |
| CNN throughput (B=4) | 3 526 cyc = 17.6 µs | 479 cyc/img = **418 k img/s** | 98 % / 79 % | 4.62 W | 32/32 |

The latency points are design v2 ([§4.9](#49-design-space-exploration-parallelism-and-pipelining))
after timing closure: a systolic DSP cascade, a 1-DSP requantizer and a pipelined argmax
([§4.4](#44-int8-dsp-packing-dot_packedsv-two-macs-per-dsp-slice), [§4.10](#410-vivado-implementation-results)).
They cost 29 (DNN) and 39 (CNN) cycles of latency over the unpipelined v2. The throughput
points process B images in lockstep ([§4.11](#411-throughput-design-point-image-lanes)).
Raw logs and Vivado numbers: `results/fpga/`.

### All platforms (laptop: Ryzen 7 7435HS + RTX 4060 Laptop GPU)

Median of three runs. "Latency" is one image at batch 1 with the input already in
memory; "throughput" is the best batch size for that implementation. FPGA = KV260 cycle
counts at the 200 MHz every design meets post-route.

| | DNN latency | DNN throughput | CNN latency | CNN throughput |
|---|---|---|---|---|
| CPU INT8 naive, 1 thread (GCC -O3) | 26.9 µs | 37 k img/s | 2 251 µs | 491 img/s |
| CPU INT8 optimized (AVX2 + threads) | 13.3 µs | 316 k img/s | 318 µs | 23.4 k img/s |
| PyTorch FP32, CPU | 169 µs | 176 k img/s | 818 µs | 6.6 k img/s |
| PyTorch FP32, GPU | 832 µs | 6.15 M img/s | 1 740 µs | 406 k img/s |
| CUDA INT8, naive kernels | 116 µs | 503 k img/s | 271 µs | 167 k img/s |
| **CUDA INT8, optimized** (CUDA Graph at batch 1) | 31.0 µs | **24.3 M img/s** | 25.0 µs | **3.95 M img/s** |
| **FPGA latency point** (B=1) | **3.44 µs** | 497 k img/s | **7.30 µs** | 218 k img/s |
| **FPGA throughput point** (B=3 / B=4) | 4.24 µs | **1.37 M img/s** | 17.6 µs | **418 k img/s** |

**FPGA speedup** (each "A / B" pair is DNN / CNN; latency from the latency point,
throughput from the throughput point):

| vs | CPU naive | CPU AVX2 | PyTorch CPU | PyTorch GPU | CUDA naive | CUDA optimized |
|---|---|---|---|---|---|---|
| Batch-1 latency | 7.8× / 308× | 3.9× / 44× | 49× / 112× | 242× / 238× | 34× / 37× | **9.0× / 3.4×** |
| Throughput | 37× / 851× | 4.3× / 18× | 7.8× / 63× | 0.22× / 1.03× | 2.7× / 2.5× | 0.056× / 0.11× |

**Optimized CUDA vs PyTorch on the same GPU:** 27× / 70× lower batch-1 latency and
4.0× / 9.7× higher throughput. **CUDA vs FPGA throughput:** the GPU is 17.8× / 9.5× higher
than the throughput points (49× / 18× against the latency points).

**Energy per image** (FPGA: Vivado estimate; GPU: NVML at batch 4096):

| | DNN | CNN |
|---|---|---|
| CUDA optimized, RTX 4060 | 2.5 µJ (52.5 W) | 15.2 µJ (59.2 W) |
| FPGA throughput point | **2.2 µJ** (3.0 W) | 11.1 µJ (4.6 W) |
| FPGA latency point | 3.7 µJ (1.8 W) | **9.8 µJ** (2.1 W) |

The FPGA draws 1/13 to 1/28 of the GPU's power and spends 1.15× (DNN) to 1.55× (CNN)
less energy per image at its best design point.

**Observations:**
1. **Latency vs throughput is the central trade-off.** The FPGA streams one image
   through dedicated per-layer engines with no launch overhead, so it wins batch-1
   latency against every implementation. The GPU needs thousands of images in flight
   to fill its SMs, so it wins throughput by about an order of magnitude, even against
   the FPGA throughput points that fill 90–98 % of the chip's DSPs.
2. **Framework overhead dominates batch-1 GPU latency.** Eager PyTorch takes 832 µs
   for a 235 k-MAC network, slower than one CPU core; hand-written kernels plus CUDA
   Graphs bring that to 31 µs.
3. **The CNN is where the FPGA shines against CPUs.** Its fully streaming conv→pool
   pipeline gives 44× lower latency than an AVX2 core. The small, memory-bound DNN gives
   only 4×: one AVX2 core already does 32 INT8 MACs per instruction.
4. **Multithreading hurts CPU latency at batch 1** (13 µs → over 1 ms for the DNN).
   Waking worker threads costs more than the work per layer, so threads only help
   throughput; the tables quote the best thread count per column.
5. **The "naive" CPU baseline depends on the compiler.** GCC -O3 auto-vectorizes the
   naive loops (26.9 µs for the DNN); MSVC /O2 does not (195 µs). All CPU numbers use
   GCC, the same compiler as the cloud run and the KV260 build.

### GPU energy (NVML board power)

| | Batch | Power | Throughput | Energy / image |
|---|---|---|---|---|
| DNN | 1 | 33.6 W | 39.7 k img/s | 878 µJ |
| DNN | 4096 | 52.5 W | 20.7 M img/s | **2.5 µJ** |
| CNN | 1 | 41.2 W | 35.3 k img/s | 1 167 µJ |
| CNN | 4096 | 59.2 W | 3.92 M img/s | **15.2 µJ** |

The FPGA side has Vivado vectorless estimates so far (1.8–4.6 W at 200 MHz, compared with
the GPU in the energy table above and in [§4.10](#410-vivado-implementation-results)); a
board measurement is on the roadmap.

---

## 2. Repository layout

```
model/                     shared by both platforms
  hw_config.json           layer shapes + FPGA parallelism (single source of truth)
  mnist.py                 dataset download/loader (no torchvision)
  train.py                 FP32 training (PyTorch)
  quantize.py              post-training INT8 quantization + accuracy/size report
  golden.py                bit-exact integer reference = the arithmetic spec
  export.py                writes FPGA .mem files, GPU .bin files, test vectors
  out/                     trained FP32 + INT8 parameters, quant_report.json
fpga/
  rtl/                     synthesizable SystemVerilog
    dnn_top.sv, cnn_top.sv network tops (layer-pipelined dataflow)
    fc_layer.sv            fully-connected engine
    conv3x3_layer.sv       streaming 3x3 conv engine (line buffers)
    dot_packed.sv          2 INT8 MACs per DSP48E2
    requant.sv             INT32 -> INT8 requantization + ReLU
    maxpool2x2.sv          streaming 2x2 max pool
    stream_gearbox.sv, stream_fifo.sv, sync_fifo.sv, adder_tree.sv, argmax_stream.sv
    accel_ctrl.sv          run-control FSM + performance counters
  tb/                      system testbench + DSP-packing unit test
  sim/run_sim.sh           Verilator build-and-run
  mem/                     exported weights and test vectors ($readmemh)
gpu/
  src/common.cuh           types, requant epilogue
  src/gemm.cuh             GEMM optimization ladder v0..v4 + warp GEMV
  src/conv.cuh             naive conv, im2col, max pool, fused conv+pool
  src/network.cuh          DNN/CNN forward passes per configuration
  src/bench.cu             correctness, ladder, batch sweep, CUDA Graphs, energy
  profile_ncu.py           Nsight Compute profiling of every kernel variant
  CMakeLists.txt
baselines/
  cpu_int8/cpu_infer.cpp   CPU INT8 baseline: naive + optimized (AVX2/NEON, threads)
  cpu_int8/CMakeLists.txt
  pytorch_bench.py         FP32 PyTorch baseline on CPU and CUDA
results/
  fpga/                    RTL simulation logs
  compare.py               builds all speedup tables -> results/summary.md
  cpu/ cpu_arm/ pytorch/ gpu/   written by the laptop / KV260 runs
```

---

## 3. Models and the shared INT8 arithmetic

### 3.1 Networks

```
DNN  784 ──FC──▶ 256 ─ReLU─FC──▶ 128 ─ReLU─FC──▶ 10 ──▶ argmax

CNN  28×28×1 ─conv3×3─▶ 28×28×16 ─ReLU─pool─▶ 14×14×16
             ─conv3×3─▶ 14×14×32 ─ReLU─pool─▶ 7×7×32 = 1568
             ──FC──▶ 64 ─ReLU─FC──▶ 10 ──▶ argmax
```

| | DNN | CNN |
|---|---|---|
| MACs per image | 234 752 | 1 117 056 (conv2 alone: 903 168) |
| Character | memory/GEMV-bound | compute-bound convolutions |

The models are small on purpose. On the GPU, **batch size** creates the load that
makes each kernel optimization visible: at batch 4096, DNN fc1 is a 4096×784×256
GEMM (0.8 G MACs). Batch 1 is where the FPGA's latency advantage shows.

### 3.2 Quantization scheme

The spec lives in `model/golden.py`, and every implementation must match it bit for bit:

```
x_q   = pixel >> 1                       input, 7-bit unsigned [0,127]
w_q   = round(w / s_w[c]),  |w_q| ≤ 127  symmetric, per output channel
acc   = b_q[c] + Σ w_q[c,k] · x_q[k]     INT32
y_q   = clamp((acc · M[c] + 2^(sh[c]-1)) >> sh[c], 0, 127)   hidden layers
logit = acc                              last layer, argmax on INT32
```

* **Per-channel symmetric weights** keep the zero-point at 0, so there are no
  cross-terms and zero padding stays exact.
* **Activations are unsigned 7-bit.** After ReLU they are never negative, and keeping
  them below 128 is what makes the FPGA DSP-packing trick safe (§4.4).
* **Requantization without floating point**, following Jacob et al. (CVPR 2018): the
  real rescale factor `s_x·s_w[c]/s_y` is written as `M·2^-sh` with a 15-bit integer `M`.
  It costs one 32×16 multiply, a rounding add and a shift. ReLU becomes the lower clamp
  at 0, so it is free.
* **Calibration:** activation scales come from the 99.99th percentile over 2 000 training
  images. Training already feeds the network `(pixel>>1)/127.5`, so input
  quantization adds no error.
* Convolutions are NHWC, and weights are `[cout][ky][kx][cin]`. The CNN flattens in NHWC
  order, so the FPGA never has to reorder data before fc1.

---

## 4. FPGA accelerator in detail

### 4.1 Architecture

Each network is a **layer-pipelined dataflow**. Each layer is a separate hardware
engine with its own weights in on-chip memory, its own FSM, and valid/ready
(AXI-Stream-style) handshakes on its input and output. Several images are in flight
at once, one per layer.

```
                 ┌──────────────────────── accel_ctrl: run FSM + perf counters ───────────────────────┐
 pixels 64b/beat │                                                                                     │
 ───────────────▶│ >>1 ─▶ 8→16B ─▶ fc1 784→256 ─▶ 32→16B ─▶ fc2 256→128 ─▶ fc3 128→10 ─▶ argmax ─▶│ class + logits
                 │                 32 lanes×16              16 lanes×16    10 lanes×16             │
                 └─────────────────────────────────────────────────────────────────────────────────┘
                                                    dnn_top

 pixels ─▶ >>1 ─▶ gearbox 8→1 ─▶ conv1 1→16 ─▶ pool ─▶ FIFO ─▶ conv2 16→32 ─▶ pool ─▶ gearbox 32→16
                                 16 lanes×9 taps                 8 lanes×144 taps
        ─▶ fc1 1568→64 ─▶ fc2 64→10 ─▶ argmax                                          cnn_top
           16 lanes×16    10 lanes×16
```

**Three levels of pipelining and parallelism:**
1. **Inside each layer, the datapath is pipelined:**
   BRAM read → packed multiply → chunk sum → adder tree → accumulate → requant
   multiply → round/shift → saturate. A new MAC beat starts **every cycle**.
2. **Across layers, the network is pipelined:** every layer is an independent engine
   with its own FSM and its own buffers.
   * The FC layers double-buffer their input, so layer *l* works on image *n* while
     layer *l−1* works on image *n+1*.
   * The conv layers stream: conv2 starts on an image's first rows while conv1 is
     still producing its last rows.
3. **Inside each layer, the work is parallel:**
   * FC layers: `P_OUT` output neurons × `P_IN` inputs per cycle.
   * Conv layers: `P_OUT` output channels × 9 taps × `Cin` channels per cycle.

| Layer (v2) | Engine | Parallel MACs/cycle | Cycles/image | DSP48E2 (packed / unpacked) |
|---|---|---|---|---|
| DNN fc1 | fc_layer P_IN=16, P_OUT=32 | 512 | 392 | 256 / 512 |
| DNN fc2 | fc_layer 16×16 | 256 | 128 | 128 / 256 |
| DNN fc3 | fc_layer 16×10 | 160 | 8 | 80 / 160 |
| CNN conv1 | conv3x3 P_OUT=16, 9 taps | 144 | 900 | 72 / 144 |
| CNN conv2 | conv3x3 P_OUT=8, 144 taps | 1 152 | 844 | 576 / 1 152 |
| CNN fc1 | fc_layer 16×16 | 256 | 392 | 128 / 256 |
| CNN fc2 | fc_layer 16×10 | 160 | 4 | 80 / 160 |

The DSP column counts multiply DSPs only. Each requantizer lane adds one more (§4.4). With requantizers included, v2 needs about **560 DSPs (DNN)** and
**about 940 DSPs (CNN)** out of 1 248 on the XCK26.

**Without DSP packing, the v2 CNN would need about 1 790 DSPs and would not fit at
all.** Packing is what makes this level of parallelism possible. These are design-level
counts. Vivado's real figures are 609 (DNN) and 1 001 (CNN) DSPs, higher mainly because
each requantizer takes 3 DSPs ([§4.10](#410-vivado-implementation-results)).

**Pipeline balancing:** the slowest layer sets the throughput, so parallelism goes where
the cycles are.
* CNN: conv1 (900 cycles) and conv2 (844) are almost equal; fc1 (392) has slack.
* DNN: fc1 (392 cycles) dominates, and the input stream itself needs 98 cycles per image.

Each layer's parallelism is set in `model/hw_config.json` and by the top-level parameters.

### 4.2 Control: FSMs everywhere

| FSM | States | Role |
|---|---|---|
| `accel_ctrl` | `IDLE → RUN → DONE` | admits exactly `num_images × 98` input beats, counts results, owns the perf counters |
| `fc_layer` compute | `IDLE → RUN` | iterates `for g in groups: for kb in K/P_IN`, one weight word per cycle |
| `fc_layer` fill | bank-select + full flags | writes the incoming vector into whichever activation bank is free |
| `conv3x3_layer` feeder | padded raster counters `(pr, pc)` | inserts zero padding, advances the sliding window, issues `G` output groups per pixel |
| `maxpool2x2` | row/column parity | even rows: store pair maxima; odd rows: combine and emit |
| `stream_gearbox` | count/hold | width conversion between layers |

### 4.3 Fully-connected engine (`fc_layer.sv`): tiled GEMV in hardware

**Schedule (output stationary):**
```
for g in 0 .. N/P_OUT-1:            # one group of P_OUT output neurons
    acc[0..P_OUT-1] = bias           # accumulators live in registers
    for kb in 0 .. K/P_IN-1:         # stream K, P_IN inputs per cycle
        a   = act_mem[kb]            # P_IN activations, broadcast to every lane
        w   = w_mem[g*KB + kb]       # P_OUT × P_IN weights in ONE wide read
        acc[j] += dot(w[j], a)       # P_OUT lanes in parallel
    emit requant(acc)                # P_OUT outputs as one stream beat
```

* **Why output stationary:** the partial sums never leave the lane registers, so no
  memory is needed for partial results. Each activation word read from BRAM is reused
  `P_OUT` times (it is broadcast to all lanes).
* **Wide weight word:** each cycle needs `P_OUT × P_IN` weights (512 bytes for DNN fc1 in v2).
  The export script lays them out so one BRAM word holds exactly what one cycle consumes.
  Vivado builds that word from several BRAMs side by side. This is the hardware version
  of a coalesced load.
* **Double-buffered activations:** `act_mem` has two banks. While the engine computes
  image *n* from one bank, the previous layer fills the other bank with image *n+1*, so
  there are no fill bubbles. Two `full` flags plus `fsel`/`csel` pointers hand the banks
  back and forth.
* **No bubbles between groups:** the next group's first beat is issued in the cycle after
  the previous group's last beat. The finished accumulator is captured for
  requantization in the same cycle the new group's bias loads (`acc_done`, `mq_hold`).
* **Back-pressure by credits:** results go into a 4-entry FIFO. A new group may start
  only if `fifo_count + groups_in_flight < 4`, so a slow consumer stalls the engine
  instead of losing data.
* **Pipeline:** issue → BRAM read (1) → `dot_packed` (12, systolic, §4.4) → accumulate (1)
  → `requant` (3) → FIFO. The stage indices and the credit depth are derived from the
  `dot_packed` latency, so changing it cannot misalign the bias read.

**Measured:** DNN fc1 issues a MAC beat in **97.7 %** of all cycles across a 32-image run
(392 of the 401 cycles per image; it was 99.1 % in v1).

### 4.4 INT8 DSP packing (`dot_packed.sv`): two MACs per DSP slice

A DSP48E2 has a 27×18-bit multiplier, much wider than an 8×8 product. Two output lanes
that share the same activation `a` (always true here, because activations are broadcast)
can share one multiplier (Xilinx WP486):

```
A port (27 bit) = w1 · 2^18 + w0        two signed INT8 weights
B port (18 bit) = a                     shared unsigned 7-bit activation
P = A · B       = (w1·a) · 2^18 + (w0·a)
```

Summing P over a chunk of 8 terms gives `H·2^18 + L` with `L = Σ w0·a` and `H = Σ w1·a`.
Extraction:

```
L = signext(P[17:0])
H = P[47:18] + P[17]        # P[17] = borrow when L is negative
```

**Overflow proof:** `|w| ≤ 127` and `0 ≤ a ≤ 127` give `|w·a| ≤ 16 129`. Eight terms give
`|L| ≤ 129 032 < 2^17 = 131 072`, so L never spills into H. This is why activations are
7-bit and chunks are 8 terms long. `PACK=0` builds two plain multipliers instead (the
ablation).

**Systolic chunk sums.** Each 8-term chunk is a chain of 8 DSP48E2s, and slice *k* adds
its product to the partial sum of slices 0..*k*−1 through the dedicated cascade
(`PCIN + M`). The first version summed the chain within one cycle, 8 DSPs deep, which
limited the clock to about 114 MHz ([§4.10](#410-vivado-implementation-results)). Now
every slice registers its result (P register), so no path crosses more than one DSP per
cycle. A registered chain needs skewed operands: term *i* must arrive *i* mod 8 cycles
after term 0. `term_skew` does this once per shared operand, as SRL delay lines in LUTs:
the weight word once per layer (shared by every image lane), and each lane's activations
once (shared by every output pair). The chunk results go through a registered adder tree,
with a second register level above 4 chunks (conv2 has 18). Latency is 12 cycles (13 for
conv2), against 3 before. That adds 27 cycles (DNN) and 37 (CNN) to the end-to-end latency
and leaves throughput unchanged.

**Verified by** `tb_dot_packed.sv`: 20 000 vectors of 144 terms through `term_skew` and
`dot_packed`, including the worst-case corners (all weights ±127 with all activations 127).
Zero errors. Both network tops are also bit-exact with `PACK=1` and with `PACK=0`.

**Requantization in one DSP.** `requant` multiplies a 27-bit accumulator by the 15-bit `M`
and adds the rounding constant on the C port, one `A·B+C` per lane. The first version used
a full 32×16 multiply, which took three DSPs per lane. 27 bits is exact: `export.py`
checks that every layer's worst-case accumulator, `max(Σ|w|·127 + |b|)`, is below 2^26
(the largest is CNN fc1, at 2^23.4).

### 4.5 Convolution engine (`conv3x3_layer.sv`): streaming im2col

On a GPU, im2col copies every 3×3 patch into a matrix, which multiplies memory traffic
by 9. The FPGA builds the same patches **on the fly** from two line buffers and a 3×3
register window:

```
               ┌──────────┐ lb1[pc] (row pr-2)          win[0][0..2]
 input pixel ─▶│ lb0 (W+2)│──▶ lb1 (W+2) ──────────────▶ ← shift ←
 (zero if pad) └──────────┘ lb0[pc] (row pr-1)          win[1][0..2]
       │                                               ← shift ←
       └─────────────────────────────────────────────▶ win[2][0..2]
```

* Every input pixel is read from the stream **exactly once**. Each shift of the window
  produces a complete 3×3×CIN patch, which `G = COUT/P_OUT` groups of `P_OUT` channels
  then use for one cycle each.
* **Padding** costs no memory: the feeder walks the padded `(H+2)×(W+2)` raster and
  injects zeros outside the image. A window is valid only once two padded rows and
  columns have passed.
* **Fused epilogue:** each lane's dot product goes through `+ bias → requant → ReLU` in
  the same pipeline. A collector assembles the `G` groups into one COUT-wide output pixel.
  No INT32 feature map exists anywhere.
* The same credit-based FIFO scheme as `fc_layer` lets the window advance while earlier
  pixels are still in the pipeline (fully pipelined: one group per cycle).
* `conv2` has 144-term dot products (9 taps × 16 channels) on 8 lanes: 1 152 MACs per
  cycle on 576 packed DSPs.

### 4.6 Streaming max pool and layer fusion (`maxpool2x2.sv`)

The pool sits directly behind its conv and keeps only **one row buffer of W/2 pixels**.
Even rows store the maximum of each horizontal pair; odd rows combine with the stored
value and emit. Conv, ReLU, requantization and pooling therefore form one fused
pipeline, and neither the pre-pool nor the pooled feature map is ever stored in full.

**An optimization found in simulation:** the pool only emits during odd rows. This
starved conv2 for a whole row at a time, and conv2 then stalled conv1. Adding a
16-entry `stream_fifo` between pool1 and conv2 decoupled the two:

| CNN v1, 8-image run | Without FIFO | With FIFO |
|---|---|---|
| Cycles per image | 2 297 | 1 760 (**1.30× throughput**) |
| Latency | 13.9 µs | 11.5 µs |
| conv1/conv2 MAC utilization | 68.3 % | 89.1 % (92.1 % over 32 images) |

### 4.7 Performance counters (`accel_ctrl.sv`): the FPGA's Nsight

The hardware counts `cyc_total`, `cyc_first` (first-image latency), and for every layer
the cycles it is busy and the cycles its MAC array actually issues. Utilization is
`mac_cycles / total_cycles`, the same question Nsight's "SM throughput %" answers. The
testbench prints them, and on the board they will be read over AXI-Lite.

### 4.8 Verification

* `fpga/tb/tb_top.sv` streams 32 real MNIST test images through `dnn_top`/`cnn_top` and
  compares **all 10 INT32 logits and the class** for every image against
  `fpga/mem/*_expected.mem`. That file is written by `golden.py`, the same reference the
  GPU is checked against.
* `-DSTALL` adds random gaps on the input stream and random back-pressure on the result
  port, which exercises every valid/ready path and credit counter.
* `-DPACK=0` checks that the unpacked datapath gives identical results.
* `fpga/tb/tb_dot_packed.sv` is the exhaustive-corner unit test for the packing arithmetic.

### 4.9 Design-space exploration: parallelism and pipelining

Every step below was measured in the cycle-accurate simulation and stayed bit-exact on
32 images, with and without random stalls.

| Step | Change | DNN latency | DNN throughput | CNN latency | CNN throughput |
|---|---|---|---|---|---|
| v1 | fc 16×8 lanes; conv1 8 lanes, conv2 4 lanes | 9.86 µs | 126 k/s | 13.9 µs | 87 k/s |
| v1 + FIFO | decoupling FIFO pool1→conv2 (§4.6) | — | — | 11.5 µs | 117 k/s |
| v2a | DNN fc1 32×16 (4× MACs), fc2 16×16; conv1 16 lanes, conv2 8 lanes | **3.29 µs** | **498 k/s** | 7.92 µs | 184 k/s |
| v2 | conv credit window sized to the pipeline depth | 3.29 µs | 498 k/s | **7.11 µs** | **218 k/s** |

What each step taught:
* **Parallelism has to go to the bottleneck layer.** In v1 the DNN spent 1 568 of
  1 582 cycles per image in fc1. Giving fc1 4× the MAC lanes cut latency 3× and raised
  throughput 4×.
* **More lanes expose the next pipeline limit.** With conv1 issuing every cycle (G = 1),
  its 8-entry output-credit window became smaller than its 8-cycle issue→result
  pipeline, so issue stalled about 28 % of the time. Raising the credit window to
  `2·PIPE` restored full rate: 1 084 → 916 cycles per image (+18 %). The
  inter-layer FIFO depth made no difference here (16, 32, 64 and 128 entries all
  measured the same), which pointed at the credit window.
* **The remaining limit is structural.** conv1 walks the 30×30 padded raster at one
  position per cycle (900 cycles). The 116 padding positions carry no MACs, so 85.6 %
  MAC utilization is 98 % of what this architecture allows. The next level would be
  pixel parallelism (two windows per cycle), at about 2× the conv1 DSPs.

### 4.10 Vivado implementation results

Vivado 2026.1, part `xck26-sfvc784-2LV-c` (KV260), out-of-context, 200 MHz clock
constraint, placed and routed. Power is Vivado's vectorless estimate. Full table:
`results/fpga/vivado_results.md`.

| Design point | DSP48E2 | CLB LUTs | FFs | BRAM | WNS / WHS | Power |
|---|---|---|---|---|---|---|
| DNN latency (B=1) | 513 (41 %) | 13 090 (11 %) | 23 659 | 87.5 | **+0.173** / +0.025 ns | 1.84 W |
| DNN throughput (B=3) | 1 129 (90 %) | 23 971 (20 %) | 25 765 | 81 | **+0.013** / +0.031 ns | 3.03 W |
| CNN latency (B=1) | 897 (72 %) | 23 753 (20 %) | 33 284 | 30.5 | **+0.218** / +0.032 ns | 2.13 W |
| CNN throughput (B=4) | 1 217 (98 %) | 92 753 (79 %) | 72 850 | 40 | **+0.063** / +0.034 ns | 4.62 W |

**How v2 got to 200 MHz.** As first written, the DNN closed at about 114 MHz (−3.78 ns),
and the CNN was the same (−3.53 ns after synthesis). Three changes fixed it, each
bit-exact and checked in simulation:
1. **Systolic DSP cascade** ([§4.4](#44-int8-dsp-packing-dot_packedsv-two-macs-per-dsp-slice)).
   Vivado had mapped each 8-term chunk onto the DSPs' cascade adders, but summed through
   all 8 slices in one cycle (19 logic levels). Registering every slice and skewing the
   operands removed that path for +9 cycles per layer.
2. **Pipelined argmax.** With the DSPs fixed, the remaining failures (−1.55 ns on 4
   endpoints) were ten sequential 32-bit compares in one cycle. A two-stage compare tree
   fixed them for +2 cycles.
3. **Fewer DSPs.** The requantizer used 3 DSPs per lane (a 32×16 multiply over two
   DSPs, plus one for the rounding add); a 27-bit accumulator makes it one exact A·B+C.
   conv1's 9-term dot products had built 7 zero-adding DSPs per output pair in their
   partial second chunk, and now pad with registers. DNN: 609 → 513 DSPs. CNN: 1 001 → 897.

Vivado's register merging also had to be switched off (`-keep_equivalent_registers`).
It merged the identical per-dot-product operand registers into one high-fanout register
that missed timing by 0.12 ns; kept separate, each sits in its DSP's input register.

### 4.11 Throughput design point: image lanes

The v2 designs minimize latency: one image per layer engine at a time. The GPU wins
throughput because it works on thousands of images at once. The FPGA counterpart is
**image lanes**: every layer takes a parameter `B` and processes B images in lockstep.

* **Weights are read once and used B times.** Each weight word from BRAM is broadcast to
  B copies of the dot-product lanes, which is the hardware version of batching. Weights
  are the expensive operand (fc1 alone is 196 KiB), so only the cheap parts are
  replicated: activations, dot products, accumulators and requantizers.
* **The control is shared.** FSMs, credit counters, line-buffer addressing and weight
  addresses exist once; only the data paths are B wide. Every stream beat carries lane *b*
  in its *b*-th slice. Max pooling is per byte, so a B-lane pool is just a pool over B·C
  channels.
* **Latency is unchanged, and throughput scales with B.** `B = 1` is the latency design,
  cycle for cycle.
* **The design points live in `hw_config.json`.** `dnn`/`cnn` are the latency points,
  `dnn_tp`/`cnn_tp` the throughput points, each with its own B and per-layer
  parallelism. `export.py` writes each point's weight layout plus `<design>_params.svh`
  with the matching top-level parameters, which the testbench (`-DTP`) and the
  synthesis wrapper include.

* **LUT multipliers where DSPs are scarce.** A layer can build its multipliers from
  LUTs instead of DSPs (`"mult": "lut"` in `hw_config.json`, `PACK = 2` in `dot_packed`).

**Sizing the throughput points.** Simply multiplying the latency design by B would need
B× the multiply DSPs, so each point is rebalanced for the XCK26's 1 248 DSPs:
* **DNN, B = 3:** fc1 keeps its 32 × 16 lanes per image. fc2 drops from 16 to 8 output
  lanes and fc3 from 10 to 2, because both had slack (fc3 used to be busy 2 % of the
  time on 80 DSPs). That gives 1 129 DSPs and 146 cycles per image, **2.75×** the latency
  point.
* **CNN, B = 4:** conv2 does 81 % of the CNN's MACs, so it gets the DSPs, 4 output lanes
  per image. conv1, fc1 and fc2 multiply in LUTs, which were 80 % idle. That gives
  1 217 DSPs, 79 % of the LUTs and 479 cycles per image, **1.92×** the latency point.
  An all-DSP version with B = 3 closed timing at 93 % of the DSPs but reached only about
  1.5×. The CNN gains less than the DNN because its latency design already used 72 % of
  the DSPs.

**Results** (XSim bit-exact vs `golden.py`; Vivado post-route at 200 MHz):

| Design | B | Cycles/image | Throughput | vs latency point | Energy/image (est.) |
|---|---|---|---|---|---|
| DNN latency point | 1 | 402 | 497 k img/s | 1× | 3.7 µJ |
| **DNN throughput point** | 3 | 146 | **1.37 M img/s** | **2.75×** | **2.2 µJ** |
| CNN latency point | 1 | 918 | 218 k img/s | 1× | 9.8 µJ |
| **CNN throughput point** | 4 | 479 | **418 k img/s** | **1.92×** | 11.1 µJ |

Simulation-only steps along the way, at the latency point's parallelism: B = 2 reached
205 / 466 cycles per image (DNN / CNN), and B = 4 reached 109 / 241. Neither fits the
chip; they show that lanes scale almost linearly when the resources are there.

---

## 5. CUDA implementation in detail

All kernels are in `gpu/src/`. Every FC kernel computes `Y[M][N] = epilogue(X[M][K] ·
W[N][K]ᵀ)` with INT8 inputs, INT32 accumulation and the same fused
bias+requant+ReLU epilogue (`store_out` in `common.cuh`). The ladder therefore changes
one thing at a time. `bench` first checks that **every configuration is bit-exact**
against `golden.py` on all 10 000 test images, and only then times anything.

### 5.1 GEMM ladder (`gemm.cuh`), used by every FC layer and by im2col convolutions

#### v0 — naive (`gemm_v0_naive`)
* **What:** one thread per output. `threadIdx.x` picks the row of X (the batch item),
  and each thread loops over K.
* **Why it is slow:** at each step, the 32 threads of a warp read `X[row][k]` for 32
  different rows that are K bytes apart. That is 32 separate memory transactions for
  32 useful bytes.
* **Nsight signal:** sectors per load request close to 32 (the worst case), and low DRAM
  efficiency despite a lot of traffic.

#### v1 — memory coalescing (`gemm_v1_coalesced`)
* **What:** swap the thread mapping (`threadIdx.x` → output column `n`) and store the
  weights transposed, `Wᵀ[K][N]`. The transpose is done once, at load time.
* **How it works:** the GPU combines the addresses requested by the 32 threads of a warp
  into as few 32-byte sectors as possible. Now lane *i* reads `Wᵀ[k][n0+i]`, so 32 lanes
  read 32 consecutive bytes, one sector. `X[row][k]` is the same address for the whole
  warp, which is a broadcast. Output stores are consecutive as well.
* **Where:** all FC layers in the `coalesced` config, and the im2col GEMM in convs.
* **Nsight signal:** sectors per request drops to about 1, and DRAM throughput rises.

#### v2 — shared-memory tiling (`gemm_v2_smem`)
* **What:** each 32×32 thread block cooperatively loads a 32×32 tile of X and of Wᵀ
  into `__shared__` memory (both loads coalesced), calls `__syncthreads()`, and
  every thread then reads 32 values of each tile from shared memory.
* **Why:** in v1, every thread fetched its own copy of each operand from L2/DRAM. With
  tiling, each byte loaded from global memory is reused by 32 threads, so global
  traffic drops about 32×.
* **The two barriers:** the first `__syncthreads()` makes sure the whole tile has been
  written before anyone reads it. The second keeps fast threads from overwriting the
  tile while slow threads are still reading it.
* **Nsight signal:** much lower `dram__bytes_read`, with shared-memory load throughput
  becoming the limit.

#### v3 — register blocking (`gemm_v3_regblock`)
* **What:** a 64×64 output tile per block with 256 threads. Each thread computes a 4×4
  sub-tile kept in **registers**, using rows `ty+16i` and columns `tx+16j`.
* **Why:** in v2, every MAC needed two shared-memory loads. Here a thread loads 4 values
  of A and 4 of B into registers and performs 16 MACs: 4× more work per shared-memory
  load. The 16 independent accumulators also give the scheduler instruction-level
  parallelism to hide latency.
* **Detail:** the A tile is stored transposed (`as[k][row]`), so the reads in the inner
  loop are broadcasts. Rows are padded by one word to reduce bank conflicts on the
  transposed store.

#### v4 — vectorized loads + `__dp4a` (`gemm_v4_dp4a`)
* **What:** the same 64×64 register-blocked tile, with three more changes:
  1. **Data stays K-contiguous** (`X[M][K]`, `W[N][K]`, no transpose), so four
     consecutive K values form one 32-bit word, exactly the operand format of `__dp4a`.
  2. **16-byte vector loads** (`int4`): each thread brings in 16 bytes with one load
     instruction instead of 16 byte loads.
  3. **`__dp4a(a, b, c)`** computes `c + a0·b0 + a1·b1 + a2·b2 + a3·b3` on packed INT8 in
     one instruction: 4 MACs instead of 1.
* **Bank-conflict avoidance:** shared memory has 32 banks of 4 bytes. In the inner loop,
  16 threads read the same column of 16 *different* rows of the B tile. With a row
  stride of 16 words, all of those rows start in bank 0 or bank 16, an 8-way conflict.
  Padding each row to **17 words** (`LD4`) spreads them across 16 different banks.
* **Nsight signal:** `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` near zero,
  integer-pipe utilization up, and the kernel moving toward the compute roof.

#### Batch-1 path — warp-per-output GEMV with shuffles (`gemv_warp`)
* **Why a separate kernel:** at batch 1, a 64×64 tile is 98 % empty, and the whole
  layer is a matrix-vector product with very little work.
* **What:** one **warp** computes one output neuron. Lane *l* processes words
  `l, l+32, …` of the row with `__dp4a`, so each step of the warp is one coalesced
  128-byte request. The 32 partial sums are then folded in 5 steps with
  `__shfl_down_sync`, which passes registers directly between lanes with no shared
  memory and no `__syncthreads()`.
* **No divergence:** the neuron index is the same for the whole warp, so the
  early-exit check takes the same branch in all 32 lanes.

#### Kernel fusion of the epilogue
In every version, bias + requant + ReLU happen in registers right before the INT8
store. The `dp4a_unfused` config instead writes the INT32 accumulators to DRAM and runs
a separate `bias_requant_kernel`. That means 4 bytes written and read back per output
instead of 1, plus an extra launch. The difference between the two measures the value
of fusion.

### 5.2 Convolution kernels (`conv.cuh`)

| Variant | Kernels launched per conv layer | DRAM round trips |
|---|---|---|
| c0 `conv3x3_naive` + `maxpool2x2` | 2 | input, pre-pool map (write + read), output |
| c1 `im2col3x3` + GEMM vX + `maxpool2x2` | 3 | + the 9×-inflated patch matrix |
| c1 unfused (`dp4a_unfused`) | 4 | + an INT32 map |
| **c2 `conv3x3_pool_fused`** | **1** | input once, pooled output once |

* **c0 naive:** a direct 3×3×Cin loop per output element, with bounds checks for padding.
* **c1 im2col + GEMM:** turns the convolution into a GEMM so that the whole GEMM ladder
  applies: rows `B·H·W`, columns `9·Cin` padded to 16. This is how cuDNN-style
  libraries reuse GEMM, at the cost of 9× more input traffic.
* **c2 fused conv + bias + requant + ReLU + max pool** (one block per image):
  * The zero-padded input image goes into shared memory once, with channels packed 4 per
    int32 (Cin=1 is padded to 4 zero channels). Because the halo holds real zeros,
    the compute loop has **no border branches** and therefore no warp divergence.
  * The weights are re-laid in shared memory as `[tap][c4][cout]`. The 32 lanes of a
    warp handle consecutive output channels, so they read 32 consecutive words,
    which is conflict-free. The natural `[cout][9·Cin]` layout would place them
    `9·Cin` bytes apart.
  * Each thread computes the four conv outputs of one 2×2 pooling window with
    `__dp4a`, requantizes each one, and keeps the maximum. Only the pooled INT8 value is
    written, and threads are ordered channel-fastest, so the stores are coalesced.
  * This is the same fusion as on the FPGA (§4.6): no intermediate tensor ever reaches DRAM.
  * Trade-off: one block per image means a batch-1 run occupies a single SM. That is
    fine for throughput, but it sets the batch-1 latency floor for the CNN.

### 5.3 System-level optimizations (`bench.cu`, `network.cuh`)

* **CUDA Graphs:** at batch 1, the CNN is 6–9 tiny kernels, and CPU launch overhead
  (a few µs per launch) exceeds the GPU compute time. Capturing the whole forward pass
  once (`cudaStreamBeginCapture` … `cudaGraphInstantiate`) and replaying it with one
  `cudaGraphLaunch` removes most of that overhead. The bench reports plain-launch and
  graph latency side by side.
* **Pinned host memory** (`cudaMallocHost`) for the batch-1 run that includes host→device
  copies, so the copy is a real DMA rather than staged through pageable memory.
* **Batch sweep 1 → 8192:** shows where the GPU transitions from latency-bound to
  throughput-bound.

### 5.4 What the bench reports

| Section | Content | CSV |
|---|---|---|
| 1 | logit mismatches vs golden + accuracy, per model × config | `correctness.csv` |
| 2 | ladder: ms, GOP/s, speedup vs naive for DNN fc1, CNN conv1, CNN conv2 at batch 4096 | `ladder.csv` |
| 3 | end-to-end ms/batch and img/s for every config, B ∈ {1…8192}; CUDA Graph rows; batch-1 including copies | `sweep.csv` |
| 4 | NVML average board power → J/image at B=1 and B=4096 | `energy.csv` |

Measured on the RTX 4060 Laptop GPU, median of three runs (`results/gpu/ladder.csv`).
The Nsight Compute column is still to be filled (Roadmap).

**GEMM ladder, DNN fc1 (M=4096, K=784, N=256)**

| Variant | Time (ms) | GOP/s | Speedup | Key Nsight metric |
|---|---|---|---|---|
| v0 naive | 5.738 | 287 | 1× | |
| v1 coalesced | 1.669 | 985 | 3.4× | |
| v2 smem tiled | 1.340 | 1 227 | 4.3× | |
| v3 register blocked | 0.501 | 3 281 | 11.5× | |
| **v4 dp4a + int4** | **0.142** | **11 617** | **40.5×** | |
| v4 unfused epilogue | 0.158 | 10 405 | 36.3× | |
| warp GEMV (batch-1 kernel) | 1.031 | 1 595 | 5.6× | |

Each step pays off as expected. The largest single jump is `__dp4a` with 16-byte loads
(3.5× over register blocking), and fusing the epilogue is worth 12 % over writing INT32
and requantizing in a second kernel. The warp GEMV is slow at batch 4096 by design: it is
the batch-1 kernel.

**CNN conv layers + pool (batch 4096)**

| Variant | conv1 (ms) | Speedup | conv2 (ms) | Speedup |
|---|---|---|---|---|
| naive + pool | 4.737 | 1× | 17.081 | 1× |
| im2col + v1 coalesced + pool | 6.546 | 0.72× | 11.473 | 1.5× |
| im2col + v2 smem tiled + pool | 9.225 | 0.51× | 11.037 | 1.5× |
| im2col + v3 register blocked + pool | 4.565 | 1.0× | 8.296 | 2.1× |
| im2col + v4 dp4a + pool | 4.433 | 1.07× | 5.352 | 3.2× |
| im2col + v4, unfused | 5.065 | 0.93× | 5.807 | 2.9× |
| **fused conv+pool** | **0.371** | **12.8×** | **0.502** | **34.0×** |

**im2col does not pay for conv1.** With one input channel, every 3×3 patch is 9 bytes
padded to 16, and the output has only 16 channels, so the 64×64 GEMM tiles are 75 %
empty. Materializing the patch matrix costs more than the GEMM saves. Only the fused
kernel, which never leaves shared memory, helps (12.8×). On conv2 (144-term patches) the
GEMM ladder works as on fc1, and fusion adds another 10.6× on top of the best GEMM.

### 5.5 Energy measurement

`bench` samples `nvmlDeviceGetPowerUsage` every 5 ms while replaying a CUDA Graph for
3 s, then reports average watts, images/s and **µJ/image**. Some laptop drivers do not
expose power through NVML. In that case, run the sweep while logging
`nvidia-smi --query-gpu=power.draw --format=csv -lms 100` in a second terminal, and
divide the average power by the measured images/s. The FPGA side uses the Vivado
post-implementation power report (later, a board measurement).

On the RTX 4060 Laptop, NVML works. At batch 4096 the GPU draws 52.5 W (DNN) and
59.2 W (CNN), or 2.5 µJ and 15.2 µJ per image. At batch 1 it still draws 34–41 W while
doing almost no work, so each image costs about 0.9–1.2 mJ.

### 5.6 Baselines: CPU and PyTorch

A speedup is only meaningful against a fair baseline, so the study has four of them.
All four run the same trained networks, and the two INT8 ones run the same INT8 integers.

**CPU INT8: `baselines/cpu_int8/cpu_infer.cpp`.** Bit-exact with `golden.py`; it checks
itself before timing.

| Version | What it does | Why |
|---|---|---|
| `naive` | direct nested loops, one thread, compiled with `-O3` | the textbook implementation: "what you would write first" |
| `optimized` | **im2col** per output row; **SIMD INT8 dot products**; **register blocking** (4 output rows per pass reuse each activation vector); **persistent thread pool** | the fair, tuned CPU baseline |

SIMD per platform:
* **x86 (AVX2):** `_mm256_maddubs_epi16` multiplies 32 unsigned×signed byte pairs and
  adds neighbours to int16, then `_mm256_madd_epi16` widens to int32. This is safe
  because activations are 7-bit: `2·127·127 = 32 258 < 32 767`, so the int16 step
  cannot saturate.
* **ARM (NEON, KV260 Cortex-A53):** `vmull_s8` + `vmlal_s8`, then `vpadalq_s16`.

Thread pool: workers sleep on a condition variable between jobs, and the caller
works too. It reports 1 thread and all threads. Latency uses the best thread count,
which at batch 1 is usually one, because thread wake-up costs more than the work.

The same source builds on the laptop and natively on the KV260's ARM cores. The
"FPGA vs the CPU on the same chip" comparison is the fairest one for an edge SoC, and
it is how the TinyYOLOv3-FPGA KV260 project reported its 10.5× result.

**PyTorch FP32: `baselines/pytorch_bench.py`.** The trained FP32 model in eager PyTorch,
on CPU (1 thread and all threads) and on CUDA. This is the "no hand-written kernels at
all" reference, measured as median batch-1 latency and batch-1024/4096 throughput.

**Naive CUDA:** the `naive` row of `gpu/bench` (v0 GEMM + direct conv). Comparing it with
the optimized CUDA rows isolates the value of kernel optimization on the same GPU.

**`results/compare.py`** reads every CSV and simulation log and prints the final tables.
For each model it lists batch-1 latency and best throughput for every implementation,
with speedup columns vs CPU naive, vs CPU optimized and vs PyTorch CPU, followed by the
CUDA ladder. It also writes `results/summary.md`.

---

## 6. FPGA ↔ GPU concept map

| Idea | FPGA (this repo) | GPU (this repo) |
|---|---|---|
| Reuse an operand many times | activation word broadcast to P_OUT lanes | shared-memory tile reused by a whole block (v2) |
| Wide, efficient memory access | one wide BRAM word = all weights for one cycle | coalesced warp access (v1), `int4` vector loads (v4) |
| On-chip staging | `act_mem` double buffer, weights resident in BRAM | `__shared__` tiles, re-laid conv weights |
| More MACs per arithmetic unit | 2 INT8 MACs per DSP48E2 (`dot_packed`) | 4 INT8 MACs per `__dp4a` instruction |
| Keep partial sums local | output-stationary lane accumulators | register-blocked 4×4 accumulators (v3/v4) |
| Avoid materializing patches | line buffers + 3×3 window (streaming im2col) | im2col (c1) vs fused shared-memory tile (c2) |
| Fusion | conv→requant→ReLU→pool in one pipeline | one fused kernel (c2) + fused GEMM epilogue |
| Avoid conflicts | dedicated per-lane weight slices | padded shared memory (17-word rows), re-laid weights |
| Reduction | adder trees inside `dot_packed` | `__shfl_down_sync` warp reduction |
| Overhead at batch 1 | none: data streams straight in | kernel launches → CUDA Graphs |
| Profiling | on-chip busy/MAC counters | Nsight Compute |
| Parallelism unit | lanes and layers (spatial) | warps, blocks, SMs (temporal + spatial) |

---

## 7. Comparative study methodology

1. **Same work:** the same INT8 weights and arithmetic, checked bit-exact on both
   platforms against the same reference.
2. **Latency (batch 1):**
   * FPGA: `cyc_first` / f_clk, measured from the first input beat to the result.
   * GPU: the CUDA-Graph replay with the input already on the device, and separately with
     H2D + D2H copies included.
3. **Throughput:**
   * FPGA: steady state over 32 back-to-back images (cycles/image).
   * GPU: the best config per batch size, 1 → 8192.
4. **Energy per inference:** NVML (GPU) vs the Vivado power report, then a board
   measurement (FPGA).
5. **Efficiency:** GOP/s achieved vs each platform's peak, and utilization (FPGA
   counters vs Nsight).

**Expected shape of the result:** the FPGA should win at batch-1 latency and in energy
per image. The GPU should win by a wide margin in throughput at large batch, where
thousands of INT8 lanes run at about 2 GHz against the FPGA's ~1 700 (CNN) MAC lanes at
200 MHz. The measurements so far confirm the latency and throughput parts; the energy
comparison needs the FPGA board measurement.

| | CPU naive | CPU optimized | KV260 ARM | PyTorch CPU | PyTorch GPU | CUDA naive | CUDA optimized | FPGA KV260 |
|---|---|---|---|---|---|---|---|---|
| DNN latency, batch 1 | 26.9 µs | 13.3 µs | pending | 169 µs | 832 µs | 116 µs | 31.0 µs | 3.29 µs (sim) |
| CNN latency, batch 1 | 2 251 µs | 318 µs | pending | 818 µs | 1 740 µs | 271 µs | 25.0 µs | 7.11 µs (sim) |
| DNN throughput | 37 k/s | 316 k/s | pending | 176 k/s | 6.15 M/s | 503 k/s | 24.3 M/s | 498 k/s (sim) |
| CNN throughput | 491 /s | 23.4 k/s | pending | 6.6 k/s | 406 k/s | 167 k/s | 3.95 M/s | 218 k/s (sim) |
| Energy / image (DNN) | | | | | | | 2.5 µJ (b4096) | ~3.2 µJ (Vivado estimate) |

`python results/compare.py` fills this from the CSVs, with the speedup of every row
relative to CPU naive, CPU optimized and PyTorch CPU.

---

## 8. How to reproduce

### 8.1 Model (any machine, CPU is fine)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch numpy
cd model
python train.py            # ~1 min DNN + ~1 min CNN on 4 CPU cores
python quantize.py         # INT8 + accuracy/size report
python export.py           # fpga/mem/*.mem, gpu/data/*.bin, test vectors
```

### 8.2 FPGA simulation (Linux/WSL, Verilator ≥ 5)
```bash
fpga/sim/run_sim.sh dnn 32                # bit-exact system test, prints perf counters
fpga/sim/run_sim.sh cnn 32 -DSTALL        # with random stalls / back-pressure
fpga/sim/run_sim.sh cnn 16 -DPACK=0       # unpacked-DSP ablation
fpga/sim/run_sim.sh dnn 32 -DB=4          # 4 image lanes at the latency point's parallelism
fpga/sim/run_sim.sh cnn 30 -DTP -DSTALL   # throughput design point (B=3: images % 3 == 0)
cd fpga && verilator --binary --timing -Wno-fatal -Wno-WIDTH --top-module tb_dot_packed \
    -Mdir sim/build_dot rtl/adder_tree.sv rtl/dot_packed.sv tb/tb_dot_packed.sv && sim/build_dot/Vtb_dot_packed
```
The RTL also runs in Vivado XSim, which is how it is verified on Windows. It gives the
same cycle counts as Verilator. Run from `fpga/`, so that `mem/` resolves:
```bat
rem after <Vivado>\settings64.bat; defines go in an options file because
rem cmd.exe splits "-d N_IMG=32" at the '='
echo -sv -d N_IMG=32 -d CNN > sim.prj
dir /b /s rtl\*.sv tb\tb_top.sv >> sim.prj
xvlog -f sim.prj && xelab -O3 tb_top -s tb && xsim tb -R
```

### 8.3 GPU (RTX 4060 laptop; CUDA Toolkit ≥ 11.8, CMake ≥ 3.24)
```bash
cd gpu
cmake -B build -DCMAKE_BUILD_TYPE=Release        # Windows: add -G "Visual Studio 17 2022"
cmake --build build --config Release
mkdir -p ../results/gpu
./build/bench --data data --out ../results/gpu   # Windows: build\Release\bench.exe ...
python profile_ncu.py                            # Nsight Compute (Administrator on Windows)
```
Run `model/export.py` first: it creates `gpu/data/`.

**Windows notes (as measured).** CUDA 11.8 supports sm_89 but officially predates MSVC
19.40+. With a newer Visual Studio 2022, build from a "x64 Native Tools" prompt (or after
`vcvars64.bat`) with Ninja and allow the newer host compiler:
```bat
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
cmake --build build
```
CUDA 12.4 or newer needs neither flag.

**Run on AC power, with nothing else running.** On battery, the laptop caps CPU clocks
and GPU power, and the large-batch GPU numbers drop by about 1.6×. For the published
tables, take the median of three runs:
```bash
python results/repeat.py --runs 3 --out results/gpu -- gpu/build/bench.exe --data gpu/data
```

### 8.4 Baselines and the speedup tables
```bash
# CPU INT8 baseline (laptop: x86/AVX2). Use GCC (MinGW-w64 on Windows), not MSVC:
# MSVC does not auto-vectorize the naive loops, which inflates "speedup vs naive" ~7x.
cd baselines/cpu_int8
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ && cmake --build build
mkdir -p ../../results/cpu
./build/cpu_infer --data ../../gpu/data --out ../../results/cpu

# Same program on the KV260 (Ubuntu on the board, Cortex-A53/NEON)
g++ -O3 -mcpu=cortex-a53 -std=c++17 -pthread cpu_infer.cpp -o cpu_infer
mkdir -p ../../results/cpu_arm && ./cpu_infer --data ../../gpu/data --out ../../results/cpu_arm

# PyTorch FP32 baseline (CPU + CUDA if available). Needs a CUDA build of torch, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu130
# (with PyPI as an extra index, pip may silently pick the newer CPU-only wheel)
python baselines/pytorch_bench.py

# All tables
python results/compare.py          # prints markdown, writes results/summary.md
```
Each benchmark accepts `--out`, so any of them can be wrapped in
`results/repeat.py --runs 3 --out <dir> -- <command>` to record the per-row median.

---

<a name="roadmap"></a>
## 9. Roadmap and known limitations

* [x] **Build and run the CUDA bench on the RTX 4060.** Two build fixes were needed (CUDA
  architecture default, CUDA 11.8 graph API); all configurations are bit-exact.
* [x] **Laptop baselines:** `cpu_infer` and `pytorch_bench.py`, median of three runs.
* [ ] **KV260 ARM baseline:** `cpu_infer` on the board's Cortex-A53 cores.
* [ ] **Nsight Compute profiles** for each ladder step (`profile_ncu.py`, needs an
  Administrator terminal on Windows), with the key metric added to each row.
* [x] **Vivado synthesis for XCK26:** each packed product maps to one DSP48E2 and the
  chunk sums map to the DSP cascade ([§4.10](#410-vivado-implementation-results)).
* [x] **Close timing at 200 MHz:** systolic DSP cascade, pipelined conv2 adder tree and
  argmax; all four design points meet 200 MHz post-route.
* [x] **Requantize with one DSP per lane** instead of three (exact, since every
  accumulator is below 2^24).
* [x] **Throughput design points:** image lanes (DNN B=3, CNN B=4 with LUT multipliers),
  2.75× and 1.92× the latency points.
* [ ] **KV260 deployment:** AXI4-Lite registers (start, num_images, counters) plus an
  AXI4-Stream image input and result output, connected to an AXI DMA, driven from PYNQ
  on the Kria Ubuntu image. Then measure on-board latency and power.
* Limitations:
  * Weights are baked into BRAM at synthesis time; loading new models needs a re-build
    or a weight-load port.
  * Requantization is per output channel, but activations use one scale per tensor.
  * The FPGA results are simulation numbers until the board run.

---

## References

1. Xilinx/AMD WP486, *Deep Learning with INT8 Optimization on Xilinx Devices*: INT8 packing of two MACs per DSP48E2.
2. B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018: integer requantization `M·2^-n`.
3. J. Sommer et al., *DSP-Packing: Squeezing Low-precision Arithmetic into FPGA DSP Blocks*, arXiv:2203.11028.
4. NVIDIA, *CUDA C++ Programming Guide* (memory coalescing, shared memory banks, warp shuffle, `__dp4a`, CUDA Graphs) and *Nsight Compute* documentation.
5. MrRoy09, *TinyYOLOv3-FPGA* (KV260 NHWC line-buffer CNN accelerator with fused conv+pool): reference for KV260 practice.
