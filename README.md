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
> * FPGA RTL: **done, bit-exact in simulation** (Verilator; 32 test images per network,
>   with and without random stalls and back-pressure).
> * CUDA: **written, not yet built or run**. It is to be built and run on the RTX 4060
>   laptop, and its results will be filled into the tables below.
> * CPU INT8 baseline: **done, bit-exact on all 10 000 images** (AVX2 path verified).
>   The laptop and KV260-ARM runs are still to be done.
> * Vivado synthesis, timing and power, and the KV260 board run: **pending** (see
>   [Roadmap](#roadmap)).
>
> All FPGA throughput and latency figures below are cycle-accurate simulation numbers
> at an *assumed* 200 MHz clock, not yet confirmed by timing closure.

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

### FPGA (cycle-accurate RTL simulation, 200 MHz assumed)

| Network | Latency (1 image) | Throughput | Bottleneck utilization | Bit-exact |
|---|---|---|---|---|
| DNN | 658 cycles = **3.29 µs** | 401 cycles/img = **498 k img/s** | fc1: 97.7 % | 32/32 |
| CNN | 1 422 cycles = **7.11 µs** | 916 cycles/img = **218 k img/s** | conv1: 98 % of its 900-cycle bound | 32/32 |

This is design point **v2**, after the parallelism and pipelining exploration in
[§4.9](#49-design-space-exploration-parallelism-and-pipelining). The first design point
(v1) reached 9.9 µs / 126 k img/s (DNN) and 11.5 µs / 117 k img/s (CNN). Raw logs:
`results/fpga/`.

### Speedup over baselines (batch-1 latency)

A provisional run on the cloud CI container (Intel Xeon @ 2.1 GHz, AVX2), used to
verify the baselines. The real laptop numbers come from `results/compare.py` after
the laptop run.

| Batch-1 latency | DNN | FPGA speedup | CNN | FPGA speedup |
|---|---|---|---|---|
| CPU INT8 naive, 1 thread | 32.1 µs | **9.8×** | 512 µs | **72×** |
| CPU INT8 optimized (AVX2, best = 1 thread) | 6.0 µs | **1.8×** | 151 µs | **21×** |
| FPGA v2 (sim, 200 MHz) | 3.29 µs | — | 7.11 µs | — |

| Peak throughput | DNN | FPGA speedup | CNN | FPGA speedup |
|---|---|---|---|---|
| CPU INT8 optimized, 4 threads | 371 k img/s | **1.3×** | 18.1 k img/s | **12×** |
| FPGA v2 (sim) | 498 k img/s | — | 218 k img/s | — |

**Observations so far:**
1. **The CNN is where the FPGA shines.** Its 1 064 parallel MAC lanes and fully
   streaming conv→pool pipeline give 21× lower latency than one AVX2 core.
2. **The DNN is memory-bound and small.** One AVX2 core already does 32 INT8 MACs per
   instruction at about 3 GHz. The FPGA only won once fc1 got 512 MACs/cycle (v2).
   With v1 (128 MACs/cycle), the CPU was faster.
3. **Multithreading hurts CPU latency at batch 1** (6 µs → 129 µs for the DNN). Waking
   worker threads costs more than the work per layer. Threads only help throughput,
   which is why the table quotes the best thread count per column.

### GPU (RTX 4060 Laptop): *to be measured*

`gpu/bench` writes `results/gpu/{correctness,ladder,sweep,energy}.csv`. The tables in
[§5](#5-cuda-implementation-in-detail) and [§7](#7-comparative-study-methodology) get
filled in from those files, and `results/compare.py` adds the GPU rows to the speedup
tables (naive CUDA, optimized CUDA, PyTorch GPU).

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

The DSP column counts multiply DSPs only. Each requantizer lane adds about 2 more
(a 32×16 multiply). With requantizers included, v2 needs about **560 DSPs (DNN)** and
**about 940 DSPs (CNN)** out of 1 248 on the XCK26.

**Without DSP packing, the v2 CNN would need about 1 790 DSPs and would not fit at
all.** Packing is what makes this level of parallelism possible. These are design-level
counts; the real figures will come from the Vivado utilization report (Roadmap).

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
* **Pipeline:** issue → BRAM read (1) → `dot_packed` (3) → accumulate (1) → `requant` (3) → FIFO.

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

**Verified by** `tb_dot_packed.sv`: 20 000 vectors of 144 terms, including the
worst-case corners (all weights ±127 with all activations 127). Zero errors. Both
network tops are also bit-exact with `PACK=1` and with `PACK=0`.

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

**GEMM ladder, DNN fc1 (M=4096, K=784, N=256)**: *fill from `ladder.csv`*

| Variant | Time (ms) | GOP/s | Speedup | Key Nsight metric |
|---|---|---|---|---|
| v0 naive | | | 1× | sectors/request ≈ |
| v1 coalesced | | | | |
| v2 smem tiled | | | | |
| v3 register blocked | | | | |
| v4 dp4a + int4 | | | | bank conflicts ≈ |
| v4 unfused epilogue | | | | |

**CNN conv2 + pool (batch 4096)**: *fill from `ladder.csv`*

| Variant | Time (ms) | Speedup |
|---|---|---|
| naive + pool | | 1× |
| im2col + v1/v2/v3/v4 + pool | | |
| im2col + v4, unfused | | |
| fused conv+pool | | |

### 5.5 Energy measurement

`bench` samples `nvmlDeviceGetPowerUsage` every 5 ms while replaying a CUDA Graph for
3 s, then reports average watts, images/s and **µJ/image**. Some laptop drivers do not
expose power through NVML. In that case, run the sweep while logging
`nvidia-smi --query-gpu=power.draw --format=csv -lms 100` in a second terminal, and
divide the average power by the measured images/s. The FPGA side uses the Vivado
post-implementation power report (later, a board measurement).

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
200 MHz. These are expectations, not results; the table below is filled only from
measurements.

| | CPU naive | CPU optimized | KV260 ARM | PyTorch CPU | PyTorch GPU | CUDA naive | CUDA optimized | FPGA KV260 |
|---|---|---|---|---|---|---|---|---|
| DNN latency, batch 1 | | | | | | | | 3.29 µs (sim) |
| CNN latency, batch 1 | | | | | | | | 7.11 µs (sim) |
| DNN throughput | | | | | | | | 498 k img/s (sim) |
| CNN throughput | | | | | | | | 218 k img/s (sim) |
| Energy / image | | | | | | | | pending (Vivado power) |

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
cd fpga && verilator --binary --timing -Wno-fatal -Wno-WIDTH --top-module tb_dot_packed \
    -Mdir sim/build_dot rtl/adder_tree.sv rtl/dot_packed.sv tb/tb_dot_packed.sv && sim/build_dot/Vtb_dot_packed
```
The RTL also runs in Vivado XSim: add `fpga/rtl/*.sv` and `fpga/tb/tb_top.sv`, and set
the simulation working directory to `fpga/` so `mem/` resolves.

### 8.3 GPU (RTX 4060 laptop; CUDA Toolkit ≥ 12, CMake ≥ 3.24)
```bash
cd gpu
cmake -B build -DCMAKE_BUILD_TYPE=Release        # Windows: add -G "Visual Studio 17 2022"
cmake --build build --config Release
mkdir -p ../results/gpu
./build/bench --data data --out ../results/gpu   # Windows: build\Release\bench.exe ...
python profile_ncu.py                            # Nsight Compute (Administrator on Windows)
```
Run `model/export.py` first: it creates `gpu/data/`.

### 8.4 Baselines and the speedup tables
```bash
# CPU INT8 baseline (laptop: x86/AVX2)
cd baselines/cpu_int8
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
mkdir -p ../../results/cpu
./build/cpu_infer --data ../../gpu/data --out ../../results/cpu   # Windows: build\Release\cpu_infer.exe

# Same program on the KV260 (Ubuntu on the board, Cortex-A53/NEON)
g++ -O3 -mcpu=cortex-a53 -std=c++17 -pthread cpu_infer.cpp -o cpu_infer
mkdir -p ../../results/cpu_arm && ./cpu_infer --data ../../gpu/data --out ../../results/cpu_arm

# PyTorch FP32 baseline (CPU + CUDA if available)
python baselines/pytorch_bench.py

# All tables
python results/compare.py          # prints markdown, writes results/summary.md
```

---

<a name="roadmap"></a>
## 9. Roadmap and known limitations

* [ ] **Build and run the CUDA bench on the RTX 4060.** The code has not been compiled
  yet; fix anything the compiler finds, then fill §5.4 and §7 from the CSVs.
* [ ] **Baselines on the real machines:** `cpu_infer` + `pytorch_bench.py` on the laptop,
  `cpu_infer` on the KV260's ARM cores, then `compare.py` for the final speedup tables.
* [ ] **Nsight Compute profiles** for each ladder step (`profile_ncu.py`), with the key
  metric added to each row.
* [ ] **Vivado synthesis for XCK26:** check that each `dot_packed` packed product maps
  to one DSP48E2, close timing (200 MHz target; the conv2 144-term adder tree is the
  likely critical path and may need one more pipeline stage), and record utilization
  and power.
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
