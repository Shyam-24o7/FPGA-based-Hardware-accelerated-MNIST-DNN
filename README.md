# DNN & CNN Acceleration: FPGA vs CUDA

**The same two INT8 MNIST networks, a DNN (multilayer perceptron) and a CNN, accelerated
twice: once as a hand-written SystemVerilog dataflow accelerator on the AMD Kria KV260
FPGA, and once as hand-written CUDA kernels on an NVIDIA RTX 4060 Laptop GPU. Both are
compared against CPU and PyTorch baselines that run the same networks.**

Every implementation computes **bit-identical integers**: every logit from the RTL, from
every CUDA kernel and from the C++ baseline must equal the Python reference model
(`model/golden.py`), and every one of them does.

| | FPGA (Kria KV260, XCK26) | GPU (RTX 4060 Laptop, sm_89) |
|---|---|---|
| Language | SystemVerilog RTL, no HLS, no IP cores | CUDA C++, no cuBLAS / cuDNN |
| Clock | **200 MHz, timing closed post-route** | ~2 GHz |
| Best batch-1 latency | **3.44 µs** (DNN), **7.30 µs** (CNN) | 31.0 µs (DNN), 25.0 µs (CNN) |
| Best throughput | 1.37 M img/s (DNN), 418 k img/s (CNN) | **24.3 M img/s** (DNN), **3.95 M img/s** (CNN) |
| Power | 1.8–4.6 W (Vivado estimate) | 33–59 W (NVML, measured) |
| Energy per image, best | **2.2 µJ** (DNN), **9.8 µJ** (CNN) | 2.5 µJ (DNN), 15.2 µJ (CNN) |

**In one sentence:** the FPGA wins latency against everything (9.0× / 3.4× over optimized
CUDA, 242× / 238× over PyTorch on the same GPU) and uses less energy per image, while the GPU
wins raw throughput by 17.8× / 9.5×, even after the FPGA was scaled horizontally to fill
90–98 % of its DSP slices. (Here and below, "A / B" means DNN / CNN.)

---

## Contents

1. [The study at a glance](#1-the-study-at-a-glance)
2. [Headline results](#2-headline-results)
3. [Repository layout](#3-repository-layout)
4. [Models and the shared INT8 arithmetic](#4-models-and-the-shared-int8-arithmetic)
5. [FPGA accelerator](#5-fpga-accelerator)
   * 5.1 [Architecture: layer-pipelined dataflow](#51-architecture-layer-pipelined-dataflow)
   * 5.2 [Three levels of parallelism](#52-three-levels-of-parallelism)
   * 5.3 [Control: FSMs everywhere](#53-control-fsms-everywhere)
   * 5.4 [Fully-connected engine](#54-fully-connected-engine-fc_layersv)
   * 5.5 [INT8 DSP packing and the systolic chain](#55-int8-dsp-packing-and-the-systolic-chain-dot_packedsv)
   * 5.6 [One-DSP requantizer](#56-one-dsp-requantizer-requantsv)
   * 5.7 [Convolution engine: streaming im2col](#57-convolution-engine-streaming-im2col-conv3x3_layersv)
   * 5.8 [Pooling, fusion and the pipelined argmax](#58-pooling-fusion-and-the-pipelined-argmax)
   * 5.9 [Performance counters and verification](#59-performance-counters-and-verification)
   * 5.10 [Design-space exploration v1 → v2](#510-design-space-exploration-v1--v2)
   * 5.11 [Timing closure at 200 MHz](#511-timing-closure-at-200-mhz)
   * 5.12 [Horizontal scaling: image lanes](#512-horizontal-scaling-image-lanes)
   * 5.13 [Vivado implementation results](#513-vivado-implementation-results)
6. [CUDA implementation](#6-cuda-implementation)
7. [Baselines: CPU and PyTorch](#7-baselines-cpu-and-pytorch)
8. [FPGA ↔ GPU concept map](#8-fpga--gpu-concept-map)
9. [Methodology](#9-methodology)
10. [Engineering log: what broke and how it was fixed](#10-engineering-log-what-broke-and-how-it-was-fixed)
11. [How to reproduce](#11-how-to-reproduce)
12. [Roadmap and limitations](#12-roadmap-and-limitations)
13. [References](#13-references)

---

## 1. The study at a glance

```mermaid
flowchart LR
    subgraph M["model/ (Python)"]
        T["train.py<br/>FP32 DNN + CNN"] --> Q["quantize.py<br/>per-channel INT8,<br/>integer requant"]
        Q --> G["golden.py<br/>bit-exact integer<br/>reference = the spec"]
        G --> E["export.py<br/>weights + test vectors<br/>per design point"]
    end
    E -->|"$readmemh .mem<br/>+ params .svh"| F["FPGA RTL<br/>fpga/rtl<br/>KV260 @ 200 MHz"]
    E -->|".bin"| C["CUDA kernels<br/>gpu/src<br/>RTX 4060"]
    E -->|".bin"| B["Baselines<br/>C++ INT8 naive / AVX2<br/>PyTorch FP32 CPU / GPU"]
    F -->|"logits == golden?"| V{"bit-exact<br/>check"}
    C -->|"logits == golden?"| V
    B -->|"logits == golden?"| V
    V --> R["results/compare.py<br/>latency, throughput,<br/>energy, speedups"]
```

* **One arithmetic spec.** `golden.py` defines every integer operation: quantized inputs,
  INT8 weights, INT32 accumulation, fixed-point requantization and argmax. The FPGA, the
  GPU and the C++ baseline are all checked against it, logit by logit.
* **Two accelerators, built the same way.** Each is optimized step by step, and every
  step is measured: a design-space walk for the FPGA (§5.10–5.12) and a kernel ladder for
  the GPU (§6).
* **Fair baselines.** Naive and SIMD-optimized C++ INT8, and FP32 PyTorch on the same CPU
  and GPU.

---

## 2. Headline results

All laptop numbers are the median of three runs on AC power (AMD Ryzen 7 7435HS, RTX 4060
Laptop GPU, CUDA 11.8). FPGA numbers are cycle-accurate simulation counts converted at the
200 MHz clock that **every FPGA design point meets after place-and-route** in Vivado 2026.1.
FPGA power is Vivado's vectorless estimate until the board measurement.

### 2.1 Accuracy (MNIST test set, 10 000 images)

| Model | Params | FP32 acc. | INT8 acc. | Drop | FP32 size | INT8 size | Reduction |
|---|---|---|---|---|---|---|---|
| DNN 784-256-128-10 | 235 k | 97.95 % | **97.88 %** | 0.07 pts | 918 KiB | 232 KiB | **74.7 % (4×)** |
| CNN 2×conv + 2×FC | 106 k | 98.99 % | **98.95 %** | 0.04 pts | 414 KiB | 104 KiB | **74.8 % (4×)** |

### 2.2 Every implementation side by side

| | DNN latency (batch 1) | DNN throughput | CNN latency (batch 1) | CNN throughput |
|---|---|---|---|---|
| CPU INT8 naive, 1 thread (GCC -O3) | 26.9 µs | 37 k img/s | 2 251 µs | 491 img/s |
| CPU INT8 optimized (AVX2 + threads) | 13.3 µs | 316 k img/s | 318 µs | 23.4 k img/s |
| PyTorch FP32, CPU | 169 µs | 176 k img/s | 818 µs | 6.6 k img/s |
| PyTorch FP32, GPU | 832 µs | 6.15 M img/s | 1 740 µs | 406 k img/s |
| CUDA INT8, naive kernels | 116 µs | 503 k img/s | 271 µs | 167 k img/s |
| **CUDA INT8, optimized** (CUDA Graph at batch 1) | 31.0 µs | **24.3 M img/s** | 25.0 µs | **3.95 M img/s** |
| **FPGA, latency point** (B = 1) | **3.44 µs** | 497 k img/s | **7.30 µs** | 218 k img/s |
| **FPGA, throughput point** (B = 3 / B = 4) | 4.24 µs | 1.37 M img/s | 17.6 µs | 418 k img/s |

### 2.3 FPGA speedups

Latency is taken from the FPGA latency point and throughput from the throughput point.
Each "A / B" pair is DNN / CNN.

| FPGA vs | CPU naive | CPU AVX2 | PyTorch CPU | PyTorch GPU | CUDA naive | CUDA optimized |
|---|---|---|---|---|---|---|
| **Batch-1 latency** | 7.8× / 308× | 3.9× / 44× | 49× / 112× | **242× / 238×** | 34× / 37× | **9.0× / 3.4×** |
| **Throughput** | 37× / 851× | 4.3× / 18× | 7.8× / 63× | 0.22× / 1.03× | 2.7× / 2.5× | 0.056× / 0.11× |

* **Hand-written CUDA vs PyTorch on the same GPU:** 27× / 70× lower batch-1 latency and
  4.0× / 9.7× higher throughput.
* **CUDA vs FPGA throughput:** the GPU is 17.8× / 9.5× ahead of the FPGA throughput
  points, down from 49× / 18× against the latency points.

### 2.4 Energy per image

| | DNN | CNN |
|---|---|---|
| CUDA optimized, RTX 4060 (NVML, batch 4096) | 2.5 µJ at 52.5 W | 15.2 µJ at 59.2 W |
| FPGA throughput point (Vivado estimate) | **2.2 µJ** at 3.0 W | 11.1 µJ at 4.6 W |
| FPGA latency point (Vivado estimate) | 3.7 µJ at 1.8 W | **9.8 µJ** at 2.1 W |

The FPGA draws 1/13 to 1/28 of the GPU's power. At its best design point it spends 1.15×
(DNN) to 1.55× (CNN) less energy per image.

### 2.5 The four FPGA design points

| Design point | B | Latency | Throughput | DSP48E2 | LUTs | Timing at 200 MHz | Power |
|---|---|---|---|---|---|---|---|
| DNN latency | 1 | 687 cyc = **3.44 µs** | 497 k img/s | 513 (41 %) | 13.1 k (11 %) | ✓ +0.173 ns | 1.84 W |
| DNN throughput | 3 | 848 cyc = 4.24 µs | **1.37 M img/s** (2.75×) | 1 129 (90 %) | 24.0 k (20 %) | ✓ +0.013 ns | 3.03 W |
| CNN latency | 1 | 1 461 cyc = **7.30 µs** | 218 k img/s | 897 (72 %) | 23.8 k (20 %) | ✓ +0.218 ns | 2.13 W |
| CNN throughput | 4 | 3 526 cyc = 17.6 µs | **418 k img/s** (1.92×) | 1 217 (98 %) | 92.8 k (79 %) | ✓ +0.063 ns | 4.62 W |

### 2.6 What the numbers say

1. **Latency vs throughput is the central trade-off.** The FPGA streams each image through
   dedicated per-layer engines with no launch overhead, so it wins batch-1 latency against
   every implementation. The GPU needs thousands of images in flight to fill its SMs, and
   then it wins throughput by about an order of magnitude.
2. **Framework overhead dominates batch-1 GPU latency.** Eager PyTorch takes 832 µs for a
   235 k-MAC network, slower than one CPU core. Hand-written kernels plus CUDA Graphs bring
   that down to 31 µs, but kernel launches still cost about 9× the FPGA's latency.
3. **The CNN is where the FPGA shines against CPUs.** The fully streaming conv→pool
   pipeline is 44× faster than an AVX2 core. The small, memory-bound DNN gains only 3.9×,
   because one AVX2 core already does 32 INT8 MACs per instruction.
4. **Horizontal scaling works, within the chip's DSP budget.** Image lanes multiplied FPGA
   throughput by 2.75× (DNN) and 1.92× (CNN). The CNN gains less because its latency
   design already used 72 % of the DSPs.
5. **The FPGA wins on energy per image** at a fraction of the power, even though it loses
   on throughput (pending a board measurement).

---

## 3. Repository layout

```
model/                         shared by every platform
  hw_config.json               layer shapes + every FPGA design point (single source of truth)
  mnist.py                     dataset download/loader (no torchvision)
  train.py                     FP32 training (PyTorch)
  quantize.py                  post-training INT8 quantization + accuracy/size report
  golden.py                    bit-exact integer reference = the arithmetic spec
  export.py                    FPGA .mem + params .svh per design point, GPU .bin, test vectors
  out/                         trained FP32 + INT8 parameters, quant_report.json
fpga/
  rtl/                         synthesizable SystemVerilog
    dnn_top.sv, cnn_top.sv     network tops (layer-pipelined dataflow, parameter B = image lanes)
    fc_layer.sv                fully-connected engine (output-stationary tiled GEMV)
    conv3x3_layer.sv           streaming 3x3 conv engine (line buffers, fused requant)
    dot_packed.sv              systolic INT8 dot products: 2 MACs per DSP48E2, or LUT multipliers
    term_skew.sv               operand skew for the systolic DSP cascade
    mul_s8u8.sv                int8 x uint8 multiplier, DSP or LUT
    requant.sv                 INT32 -> INT8 requantization + ReLU in one DSP
    maxpool2x2.sv              streaming 2x2 max pool
    argmax_stream.sv           pipelined argmax (two-level compare tree)
    stream_gearbox.sv, stream_fifo.sv, sync_fifo.sv, adder_tree.sv
    accel_ctrl.sv              run-control FSM + performance counters
  tb/                          system testbench (all design points) + DSP-packing unit test
  sim/run_sim.sh               Verilator build-and-run
  syn/                         Vivado build script, 200 MHz constraint, throughput-point wrappers
  mem/                         exported weights, design-point headers, test vectors
gpu/
  src/common.cuh               types, requant epilogue
  src/gemm.cuh                 GEMM optimization ladder v0..v4 + warp GEMV
  src/conv.cuh                 naive conv, im2col, max pool, fused conv+pool
  src/network.cuh              DNN/CNN forward passes per configuration
  src/bench.cu                 correctness, ladder, batch sweep, CUDA Graphs, energy
  profile_ncu.py               Nsight Compute profiling of every kernel variant
baselines/
  cpu_int8/cpu_infer.cpp       CPU INT8 baseline: naive + optimized (AVX2/NEON, thread pool)
  pytorch_bench.py             FP32 PyTorch baseline on CPU and CUDA
results/
  fpga/                        simulation logs of every design point + vivado_results.md
  gpu/ cpu/ pytorch/           laptop measurements (medians) + raw runs in runs/1..3
  repeat.py                    runs a benchmark N times, writes the per-row median
  compare.py                   builds every speedup table -> results/summary.md
```

---

## 4. Models and the shared INT8 arithmetic

### 4.1 Networks

```
DNN  784 ──FC──▶ 256 ─ReLU─FC──▶ 128 ─ReLU─FC──▶ 10 ──▶ argmax

CNN  28×28×1 ─conv3×3─▶ 28×28×16 ─ReLU─pool─▶ 14×14×16
             ─conv3×3─▶ 14×14×32 ─ReLU─pool─▶ 7×7×32 = 1568
             ──FC──▶ 64 ─ReLU─FC──▶ 10 ──▶ argmax
```

| | DNN | CNN |
|---|---|---|
| MACs per image | 234 752 | 1 117 056 (conv2 alone: 903 168, 81 %) |
| Character | memory/GEMV-bound | compute-bound convolutions |

The models are small on purpose. On the GPU, the **batch size** creates the load that
makes each kernel optimization visible: at batch 4096, DNN fc1 is a 4096×784×256 GEMM
(0.8 G MACs). Batch 1 is where the FPGA's latency advantage shows.

### 4.2 Quantization scheme

The spec lives in `model/golden.py`, and every implementation must match it bit for bit:

```
x_q   = pixel >> 1                       input, 7-bit unsigned [0,127]
w_q   = round(w / s_w[c]),  |w_q| ≤ 127  symmetric, per output channel
acc   = b_q[c] + Σ w_q[c,k] · x_q[k]     INT32
y_q   = clamp((acc · M[c] + 2^(sh[c]-1)) >> sh[c], 0, 127)   hidden layers
logit = acc                              last layer, argmax on INT32
```

```mermaid
flowchart LR
    P["uint8 pixel"] -->|">> 1"| X["uint7 activation<br/>0..127"]
    X --> MAC["Σ int8 w × uint7 x<br/>+ int32 bias"]
    W["int8 weight<br/>per-channel scale"] --> MAC
    MAC --> ACC["int32 accumulator<br/>abs below 2^24"]
    ACC -->|"hidden layer"| RQ["(acc·M + 2^(sh−1)) >> sh<br/>clamp 0..127 = ReLU"]
    RQ --> X2["uint7 activation<br/>next layer"]
    ACC -->|"last layer"| AM["argmax over<br/>int32 logits"]
```

* **Per-channel symmetric weights** keep the zero-point at 0, so there are no cross-terms
  and zero padding stays exact.
* **Activations are unsigned 7-bit.** After ReLU they are never negative. Keeping them
  below 128 is what makes the FPGA's DSP packing safe (§5.5) and the AVX2 `maddubs` path
  saturation-free (§7).
* **Requantization without floating point**, following Jacob et al. (CVPR 2018): the
  real rescale factor `s_x·s_w[c]/s_y` is written as `M·2^-sh` with a 15-bit integer `M`.
  ReLU becomes the lower clamp at 0, so it is free.
* **Calibration:** activation scales come from the 99.99th percentile over 2 000 training
  images. Training already feeds the network `(pixel>>1)/127.5`, so input quantization
  adds no error.
* **Layout:** convolutions are NHWC, and weights are `[cout][ky][kx][cin]`. The CNN
  flattens in NHWC order, so the FPGA never has to reorder data before fc1.
* **Accumulator bound:** every layer's worst-case `|acc| = max_c(Σ|w|·127 + |b|)` is below
  2^24 (largest: CNN fc1 at 2^23.4). `export.py` asserts it stays below 2^26, which lets the
  FPGA requantize with a single DSP (§5.6).

---

## 5. FPGA accelerator

### 5.1 Architecture: layer-pipelined dataflow

Each network is a chain of **independent layer engines**. Every engine has its weights in
on-chip memory, its own FSM, and valid/ready (AXI-Stream style) handshakes on its input
and output. Several images are in flight at once, one per engine.

**DNN** (`dnn_top.sv`):

```mermaid
flowchart LR
    IN["pixels<br/>B × 64 bit / beat"] --> Q[">> 1"]
    Q --> GB0["gearbox<br/>8 → 16 B"]
    GB0 --> FC1["fc1 784 → 256<br/>32 lanes × 16 inputs<br/>512 MAC/cycle"]
    FC1 --> GB1["gearbox<br/>32 → 16 B"]
    GB1 --> FC2["fc2 256 → 128<br/>16 lanes × 16"]
    FC2 --> GB2["gearbox<br/>16 → 16 B"]
    GB2 --> FC3["fc3 128 → 10<br/>raw int32 logits"]
    FC3 --> AM["argmax<br/>pipelined"]
    AM --> OUT["class + 10 logits<br/>per image"]
    CTRL["accel_ctrl<br/>run FSM + perf counters"] -.-> IN
    CTRL -.-> OUT
```

**CNN** (`cnn_top.sv`):

```mermaid
flowchart LR
    IN["pixels<br/>B × 64 bit / beat"] --> Q[">> 1"]
    Q --> GB0["gearbox<br/>8 → 1 px"]
    GB0 --> C1["conv1 3×3, 1 → 16<br/>line buffers + window<br/>+ requant + ReLU"]
    C1 --> P1["maxpool<br/>2×2"]
    P1 --> F["FIFO<br/>16 entries"]
    F --> C2["conv2 3×3, 16 → 32<br/>144-term dot products<br/>+ requant + ReLU"]
    C2 --> P2["maxpool<br/>2×2"]
    P2 --> GB1["gearbox<br/>32 → 16 B<br/>(NHWC flatten)"]
    GB1 --> FC1["fc1 1568 → 64"]
    FC1 --> FC2["fc2 64 → 10<br/>raw logits"]
    FC2 --> AM["argmax"]
    AM --> OUT["class + logits"]
```

No feature map is ever stored whole. conv1 → pool → conv2 → pool stream pixel by pixel
through two line buffers per conv and one row buffer per pool. The only full-image buffers
are the FC layers' double-buffered input vectors.

### 5.2 Three levels of parallelism

```
 level 3: across images      image n+2 ──▶ fc1 │ image n+1 ──▶ fc2 │ image n ──▶ fc3      (layers overlap)
 level 2: inside a layer     P_OUT output lanes × P_IN inputs per cycle (fc)
                             P_OUT channels × 9 taps × CIN per cycle (conv)
 level 1: inside a lane      BRAM read → skew → multiply → systolic chain → adder tree
                             → accumulate → requant → FIFO, a new MAC beat every cycle
 (+ level 4, §5.12)          B images in lockstep, sharing every weight read ("image lanes")
```

| Layer (latency point) | Engine | Parallel MACs/cycle | Cycles/image | DSP48E2 |
|---|---|---|---|---|
| DNN fc1 | fc_layer P_IN=16, P_OUT=32 | 512 | 392 | 256 + 32 requant |
| DNN fc2 | fc_layer 16×16 | 256 | 128 | 128 + 16 |
| DNN fc3 | fc_layer 16×10 | 160 | 8 | 80 |
| CNN conv1 | conv3x3 P_OUT=16, 9 taps | 144 | 900 | 72 + 16 |
| CNN conv2 | conv3x3 P_OUT=8, 144 taps | 1 152 | 844 | 576 + 8 |
| CNN fc1 | fc_layer 16×16 | 256 | 392 | 128 + 16 |
| CNN fc2 | fc_layer 16×10 | 160 | 4 | 80 |

**Pipeline balancing:** the slowest layer sets the throughput, so parallelism goes where
the cycles are. In the DNN, fc1 (392 cycles) dominates. In the CNN, conv1 (900) and conv2
(844) are balanced.

**Without DSP packing the CNN would need about 1 790 multiply DSPs and could not fit on the
XCK26 (1 248 DSPs).** Packing two MACs per DSP (§5.5) is what makes this level of
parallelism possible.

### 5.3 Control: FSMs everywhere

`accel_ctrl` (run control) and the `fc_layer` compute FSM:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> IDLE
    IDLE --> RUN: start
    RUN --> RUN: admit input beats, count cycles
    RUN --> DONE: last result returned
    DONE --> RUN: start
```

```mermaid
stateDiagram-v2
    direction LR
    [*] --> S_IDLE
    S_IDLE --> S_RUN: activation bank full
    S_RUN --> S_RUN: issue one weight word per cycle
    S_RUN --> S_IDLE: last beat of last group
```

| FSM | States | Role |
|---|---|---|
| `accel_ctrl` | `IDLE → RUN → DONE` | admits exactly `num_images / B × 98` input beats, counts results, owns the perf counters |
| `fc_layer` compute | `IDLE → RUN` | iterates `for g in groups: for kb in K/P_IN`, one weight word per cycle |
| `fc_layer` fill | bank-select + full flags | writes the incoming vector into whichever activation bank is free |
| `conv3x3_layer` feeder | padded raster counters `(pr, pc)` | injects zero padding, slides the window, issues `G` output groups per pixel |
| `maxpool2x2` | row/column parity | even rows: store pair maxima; odd rows: combine and emit |
| `stream_gearbox` | count/hold | width conversion between layers |
| `argmax_stream` | 3-stage pipeline + beat counter | per-group winners, then the image's winner; stalls as one unit |

### 5.4 Fully-connected engine (`fc_layer.sv`)

**Schedule (output stationary, a tiled GEMV in hardware):**

```
for g in 0 .. N/P_OUT-1:            # one group of P_OUT output neurons
    acc[0..P_OUT-1] = bias           # accumulators live in registers
    for kb in 0 .. K/P_IN-1:         # stream K, P_IN inputs per cycle
        a   = act_mem[kb]            # P_IN activations, broadcast to every lane
        w   = w_mem[g*KB + kb]       # P_OUT × P_IN weights in ONE wide BRAM read
        acc[j] += dot(w[j], a)       # P_OUT lanes in parallel
    emit requant(acc)                # P_OUT outputs as one stream beat
```

```mermaid
flowchart TB
    S["input stream<br/>B × P_IN bytes / beat"] --> AM["act_mem<br/>2 banks (double buffer)<br/>fill bank ≠ compute bank"]
    WM["w_mem (BRAM)<br/>one word = P_OUT × P_IN weights<br/>= everything one cycle needs"] --> WS["term_skew<br/>(weights, shared by all lanes)"]
    AM --> AS["term_skew<br/>(activations, per image lane)"]
    WS --> D["dot_packed × (P_OUT/2) × B<br/>systolic DSP chains"]
    AS --> D
    PM["p_mem<br/>bias, M, sh per lane"] --> ACC
    D --> ACC["accumulators<br/>B × P_OUT registers"]
    ACC --> RQ["requant × B × P_OUT<br/>(1 DSP each)"]
    RQ --> FIFO["result FIFO"]
    FIFO --> O["output stream<br/>B × P_OUT bytes / beat"]
    FIFO -.->|"credits: fifo_count + groups in flight"| D
```

* **Output stationary.** Partial sums never leave the lane registers, so no memory is
  needed for partial results. Each activation word is reused `P_OUT` times (broadcast).
* **Wide weight word.** Each cycle needs `P_OUT × P_IN` weights (512 bytes for DNN fc1).
  `export.py` lays them out so one BRAM word holds exactly what one cycle consumes, and
  Vivado builds that word from several BRAMs side by side. This is the hardware version of
  a coalesced load.
* **Double-buffered activations.** While the engine computes image *n* from one bank, the
  previous layer fills the other bank with image *n+1*, so there are no fill bubbles.
* **No bubbles between groups.** The next group's first beat issues in the cycle after the
  previous group's last beat. The finished accumulators are captured for requantization in
  the same cycle the new group's bias loads.
* **Back-pressure by credits.** A new group may start only if `fifo_count + groups in
  flight < FDEP`, so a slow consumer stalls the engine instead of losing data. FDEP and
  every pipeline stage index are derived from the `dot_packed` latency.
* **Measured:** DNN fc1 issues a MAC beat in **97.7 %** of all cycles of a 32-image run.

### 5.5 INT8 DSP packing and the systolic chain (`dot_packed.sv`)

**Two MACs per DSP48E2 (Xilinx WP486).** The DSP's multiplier is 27×18 bits, far wider
than an 8×8 product. Two output lanes that share the same activation `a` (always true
here, because activations are broadcast) can share one multiplier:

```
          26        18 17             0
 A port  [ w1 (8b)  |  sign-ext w0 (18b) ]     = w1·2^18 + w0     (two signed INT8 weights)
 B port  [ 0 ... 0 | a (8b) ]                  = a                (shared uint7 activation)
 P = A·B           = (w1·a)·2^18 + (w0·a)
          47                18 17           0
 P       [ H = Σ w1·a (30b) | L = Σ w0·a (18b) ]   after summing 8 terms
```

Extraction: `L = signext(P[17:0])`, `H = P[47:18] + P[17]` (P[17] is the borrow when L is
negative). **Overflow proof:** `|w| ≤ 127` and `0 ≤ a ≤ 127` give `|w·a| ≤ 16 129`, so 8
terms give `|L| ≤ 129 032 < 2^17`. L never spills into H. That is why activations are 7-bit
and chunks are 8 terms long.

**The systolic chain.** Each 8-term chunk is a chain of 8 DSP48E2 slices. Slice *k* adds
its product to the partial sum of slices 0..*k*−1 through the DSP's dedicated cascade port
(`P = PCIN + A·B`), so the additions cost no LUTs:

```mermaid
flowchart LR
    subgraph chunk["one 8-term chunk (8 DSP48E2, cascaded)"]
        direction LR
        D0["DSP 0<br/>P0 = w·a[0]"] -->|"PCOUT→PCIN<br/>(registered)"| D1["DSP 1<br/>P1 = P0 + w·a[1]"]
        D1 -->|"reg"| D2["DSP 2<br/>..."]
        D2 -->|"reg"| D7["DSP 7<br/>P7 = Σ 8 terms"]
    end
    D7 --> X["split H / L<br/>(registered)"]
    X --> T["adder tree over chunks<br/>1 register level,<br/>2 if > 4 chunks"]
    T --> S["s0 = Σ w0·a<br/>s1 = Σ w1·a"]
```

Every slice registers its result, so no timing path crosses more than one DSP per cycle.
The first version summed all 8 slices within a single cycle, and that limited the whole
design to about 114 MHz (§5.11). A registered chain needs **skewed operands**: term *i*
must arrive (*i* mod 8) cycles after term 0, exactly when the partial sum reaches its slice.

```
 cycle:            0     1     2     3     4   ...   7          term_skew delays term i by i mod 8
 term 0 → DSP 0   v0    v1    v2    ...                          (SRL delay lines in LUTs)
 term 1 → DSP 1         v0    v1    v2    ...
 term 2 → DSP 2               v0    v1    ...
 ...
 term 7 → DSP 7                                 v0   ...       → chunk sum of vector v0
```

`term_skew` delays each operand once and shares it: the weight word is skewed once per
layer and shared by every image lane, and each lane's activations once, shared by every
output pair. Latency is 12 cycles (13 with the two-level tree for conv2's 18 chunks), against
3 for the unpipelined version. That adds 27–39 cycles per image to the latency and nothing
to the throughput.

**Three multiplier modes** (`PACK`, chosen per layer in `hw_config.json`):

| PACK | Multipliers | Use |
|---|---|---|
| 1 | packed DSP48E2, 2 MACs per DSP | default |
| 0 | two plain multipliers per term in DSPs | ablation: shows what packing saves |
| 2 | two multipliers per term in **LUTs** (`mul_s8u8`) | frees DSPs for other layers (§5.12) |

A partial last chunk (conv1's 9-term dot products: 8 + 1) chains only its real terms in
DSPs and pads the remaining stages with plain registers, so no DSP is spent adding zero.

**Verified by** `tb_dot_packed.sv`: 20 000 vectors of 144 terms through `term_skew` and
`dot_packed`, including the worst-case corners (every weight ±127 with every activation 127).
Zero errors. Both networks are bit-exact with `PACK = 0`, `1` and `2`.

### 5.6 One-DSP requantizer (`requant.sv`)

```
 stage 1 (DSP input regs)   A = acc[26:0]   B = M (15 bit)   C = 2^(sh−1)
 stage 2 (one DSP48E2)      P = A·B + C                          ← multiply and round together
 stage 3 (fabric)           y = clamp(P >>> sh, 0, 127)          ← ReLU is the lower clamp
```

The first version multiplied the full 32-bit accumulator by `M`. Vivado split that into two
cascaded DSPs, plus a third DSP for the rounding add: **3 DSPs per output lane, 144 of the
DNN's 609 DSPs.** Feeding a 27-bit accumulator is exact, because every layer's worst case is
below 2^24 (§4.2). It makes the multiply and the rounding a single `A·B+C`.

### 5.7 Convolution engine: streaming im2col (`conv3x3_layer.sv`)

On a GPU, im2col copies every 3×3 patch into a matrix, which multiplies memory traffic by
9. The FPGA builds the same patches **on the fly** from two line buffers and a 3×3 register
window:

```
               ┌──────────┐ lb1[pc] (row pr-2)          win[0][0..2]
 input pixel ─▶│ lb0 (W+2)│──▶ lb1 (W+2) ──────────────▶ ← shift ←
 (zero if pad) └──────────┘ lb0[pc] (row pr-1)          win[1][0..2]
       │                                               ← shift ←
       └─────────────────────────────────────────────▶ win[2][0..2]   ─▶ 3×3×CIN patch
                                                                          per window shift
```

* Every input pixel is read from the stream **exactly once**. Each window shift produces a
  complete 3×3×CIN patch, which `G = COUT/P_OUT` groups of `P_OUT` channels use for one
  cycle each.
* **Padding costs no memory.** The feeder walks the padded `(H+2)×(W+2)` raster and
  injects zeros outside the image.
* **Fused epilogue.** Each lane's dot product goes through `+ bias → requant → ReLU` in the
  same pipeline, and a collector assembles the `G` groups into one COUT-wide output pixel.
  No INT32 feature map exists anywhere.
* **Credits sized to the pipeline.** With `G = 1` a window issues every cycle, so the
  output-credit window is `2 × PIPE` deep (§5.10).

### 5.8 Pooling, fusion and the pipelined argmax

**Streaming max pool (`maxpool2x2.sv`).** The pool keeps only **one row buffer of W/2
pixels**. Even rows store the maximum of each horizontal pair, and odd rows combine with
the stored value and emit. Conv, ReLU, requantization and pooling form one fused pipeline.
The pool only emits on odd rows, which starved conv2 for a whole row at a time. A 16-entry
FIFO between pool1 and conv2 decouples them, worth **1.30× CNN throughput** in v1.

**Pipelined argmax (`argmax_stream.sv`).** Once the DSP chains were pipelined, the
critical path became ten sequential 32-bit comparisons in one cycle (22 logic levels). The
argmax is now three registered stages: register the beat, find the winner of each group of
up to 4 logits with a two-level compare tree, then the winner of the groups (merged with
earlier beats when the last layer emits 2 logits per beat). The left operand always holds
the lower index, so ties resolve like `numpy.argmax`.

### 5.9 Performance counters and verification

**On-chip counters (`accel_ctrl.sv`), the FPGA's Nsight:** `cyc_total`, `cyc_first`
(first-image latency), and for every layer the cycles it was busy and the cycles its MAC
array issued. Utilization = MAC cycles / total cycles. On the board they will be read over
AXI-Lite.

**Verification:**
* `tb_top.sv` streams 32 MNIST test images through `dnn_top` / `cnn_top`, at any design
  point, and compares **all 10 INT32 logits and the class** of every image against
  `fpga/mem/*_expected.mem`, written by `golden.py`.
* `-DSTALL` adds random gaps on the input and random back-pressure on the result port,
  which exercises every valid/ready path and credit counter.
* `-DB=n` runs n image lanes; `-DTP` runs a throughput design point from its generated
  header; `-DPACK=0|2` runs the unpacked and LUT multiplier paths.
* `tb_dot_packed.sv` is the worst-case-corner unit test of the packing arithmetic.
* Simulated with Verilator (Linux) and Vivado XSim (Windows), with identical cycle counts.

### 5.10 Design-space exploration v1 → v2

Every step was measured in the cycle-accurate simulation and stayed bit-exact. The
latencies here are before the timing-closure pipelining of §5.11.

| Step | Change | DNN latency | DNN throughput | CNN latency | CNN throughput |
|---|---|---|---|---|---|
| v1 | fc 16×8 lanes; conv1 8 lanes, conv2 4 lanes | 9.86 µs | 126 k/s | 13.9 µs | 87 k/s |
| v1 + FIFO | decoupling FIFO pool1 → conv2 | — | — | 11.5 µs | 117 k/s |
| v2a | DNN fc1 32×16 (4× MACs), fc2 16×16; conv1 16 lanes, conv2 8 lanes | 3.29 µs | 498 k/s | 7.92 µs | 184 k/s |
| v2 | conv credit window sized to the pipeline depth | 3.29 µs | 498 k/s | 7.11 µs | 218 k/s |

* **Parallelism has to go to the bottleneck layer.** In v1 the DNN spent 1 568 of 1 582
  cycles per image in fc1. Giving fc1 4× the lanes cut latency 3× and raised throughput 4×.
* **More lanes expose the next pipeline limit.** With conv1 issuing every cycle, its
  8-entry credit window was smaller than its 8-cycle pipeline, so issue stalled 28 % of the
  time. A `2·PIPE` window restored full rate (+18 %). The inter-layer FIFO depth made no
  difference (16 to 128 entries), which pointed at the credit window.
* **The remaining limit is structural.** conv1 walks the 30×30 padded raster at one
  position per cycle. The 116 padding positions carry no MACs, so 85.6 % MAC utilization is
  98 % of what this architecture allows.

### 5.11 Timing closure at 200 MHz

The first Vivado run showed that the v2 cycle counts had been converted at a clock the
design did not reach. Closing timing took four changes, each bit-exact and each driven by
the timing report:

```mermaid
flowchart TB
    A["v2 as first written<br/>DNN: WNS −3.78 ns (≈ 114 MHz), 609 DSP<br/>CNN: WNS −3.53 ns, 1 001 DSP"]
    A -->|"critical path: 8 cascaded DSPs<br/>in one cycle (19 logic levels)"| B["systolic DSP chain + term_skew<br/>(§5.5)"]
    B -->|"+ 1-DSP requant (§5.6)<br/>609 → 513 DSP"| C["DNN: WNS −1.55 ns on 4 endpoints<br/>all in argmax"]
    C -->|"10 sequential 32-bit compares<br/>in one cycle (22 levels)"| D["pipelined argmax<br/>(§5.8)"]
    D -->|"last −0.12 ns: merged operand<br/>registers, fanout 16"| E["synth -keep_equivalent_registers<br/>(each register sits in its DSP)"]
    E --> F["DNN: WNS +0.173 ns ✓<br/>CNN: WNS +0.218 ns ✓<br/>(+ conv1 partial-chunk fix: 953 → 897 DSP)"]
```

| | Before | After |
|---|---|---|
| DNN latency point | 609 DSP, −3.78 ns, 658 cycles | **513 DSP, +0.173 ns, 687 cycles** |
| CNN latency point | 1 001 DSP, −3.53 ns, 1 422 cycles | **897 DSP, +0.218 ns, 1 461 cycles** |

The pipelining cost 29 (DNN) and 39 (CNN) cycles of latency. In exchange the clock is now
real, so the latency in time went from about 5.8 µs at the reachable 114 MHz to 3.44 µs.

### 5.12 Horizontal scaling: image lanes

The latency designs process one image per layer engine at a time. The GPU wins throughput
because it works on thousands of images at once. The FPGA counterpart is **image lanes**:
every layer takes a parameter `B` and processes B images in lockstep.

#### The idea: replicate the cheap parts, share the expensive ones

```mermaid
flowchart TB
    subgraph before["B = 1 (latency point)"]
        direction LR
        W1["weight word<br/>(BRAM read)"] --> L1["dot-product lanes"]
        A1["image n<br/>activations"] --> L1
        L1 --> R1["accumulators → requant"]
    end
    subgraph after["B = 3 (throughput point): same weight read, 3 images"]
        direction LR
        W2["weight word<br/>(ONE BRAM read,<br/>skewed once)"] --> LA["lanes, image n"]
        W2 --> LB["lanes, image n+1"]
        W2 --> LC["lanes, image n+2"]
        A2["image n"] --> LA
        B2["image n+1"] --> LB
        C2["image n+2"] --> LC
        LA --> RA["acc → requant"]
        LB --> RB["acc → requant"]
        LC --> RC["acc → requant"]
    end
    before ~~~ after
```

* **Weights are read once and used B times.** Each weight word from BRAM is broadcast to B
  copies of the dot-product lanes, which is the hardware version of batching. Weights are
  the expensive operand (fc1 alone is 196 KiB of BRAM), so only the cheap parts are
  replicated: activations, dot products, accumulators and requantizers.
* **The control is shared.** FSMs, credit counters, line-buffer addressing and weight
  addresses exist once; only the data paths are B wide. Replicating whole pipelines
  instead would have multiplied the BRAM and control logic as well, and the CNN would not
  have fit even twice.
* **Latency is unchanged; throughput scales with B.** `B = 1` is the latency design, cycle
  for cycle.

#### How the lanes travel through the streams

Every stream beat carries all B images side by side. Lane *b* lives in the *b*-th slice, at
every layer boundary:

```
 input beat (B = 3)    ┌────────────────┬────────────────┬────────────────┐
 192 bit               │ image 3g+2     │ image 3g+1     │ image 3g       │   8 pixels each,
                       │ px[8k..8k+7]   │ px[8k..8k+7]   │ px[8k..8k+7]   │   same positions
                       └────────────────┴────────────────┴────────────────┘
 fc1 output beat       │ lane 2: 32 B   │ lane 1: 32 B   │ lane 0: 32 B   │   P_OUT outputs per lane
 result beat           │ class, 10 logits │ class, 10 logits │ class, 10 logits │
```

What each block does with the lanes:

| Block | B images in lockstep |
|---|---|
| `fc_layer`, `conv3x3_layer` | one shared weight word, B activation vectors, B × P_OUT accumulators and requantizers |
| line buffers, 3×3 window | each entry holds B pixels side by side; one set of addresses |
| `maxpool2x2` | **unchanged**: max is per byte, so a B-lane pool is a pool over B·C channels |
| `stream_gearbox`, `argmax_stream` | B independent slices, one shared control path |
| `accel_ctrl` | counts beats per group of B images and B results per result beat |

#### Sizing for the chip: where the DSPs go

Multiplying the latency design by B needs B× the multiply DSPs, more than the XCK26 has.
Each throughput point is therefore rebalanced. Parallelism stays where the cycles are, and
the layers with slack get narrower:

```
 DSP budget of the XCK26: 1 248
 DNN latency (B=1)     ███████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░   513  (41 %)
 DNN throughput (B=3)  █████████████████████████████████████████░░░░░  1 129 (90 %)
 CNN latency (B=1)     █████████████████████████████████░░░░░░░░░░░░░░   897  (72 %)
 CNN throughput (B=4)  ████████████████████████████████████████████░░  1 217 (98 %)  + 79 % of LUTs
```

| Layer | DNN latency (B=1) | DNN throughput (B=3) | Why |
|---|---|---|---|
| fc1 784→256 | 32 lanes × 16 | 32 lanes × 16, ×3 images | the bottleneck keeps its width |
| fc2 256→128 | 16 × 16 | **8** × 16, ×3 | had slack: 128 vs 392 cycles |
| fc3 128→10 | 10 × 16 | **2** × 16, ×3 | busy only 2 % of the time on 80 DSPs |
| **Result** | 402 cycles/image | **146 cycles/image (2.75×)** | 1 129 DSPs |

| Layer | CNN latency (B=1) | CNN throughput (B=4) | Why |
|---|---|---|---|
| conv1 3×3, 1→16 | 16 channels, DSP | 8 channels, ×4, **LUT multipliers** | tiny (9 terms); LUTs were 80 % idle |
| conv2 3×3, 16→32 | 8 channels, DSP | 4 channels, ×4, DSP | 81 % of all MACs: gets the DSPs |
| fc1 1568→64 | 16 × 16, DSP | 4 × 16, ×4, **LUT** | slack at B=4 |
| fc2 64→10 | 10 × 16, DSP | 2 × 16, ×4, **LUT** | busy 0.4 % of the time on 80 DSPs |
| **Result** | 918 cycles/image | **479 cycles/image (1.92×)** | 1 217 DSPs, 92.8 k LUTs |

An all-DSP CNN throughput point (B = 3) closed timing at 93 % of the DSPs but reached only
about 1.5×. Building the small layers' multipliers in LUTs (`"mult": "lut"` in
`hw_config.json`, `PACK = 2`) freed enough DSPs for a fourth conv2 lane.

#### Results

| Design | B | Cycles/image | Throughput | vs latency point | Energy/image (est.) |
|---|---|---|---|---|---|
| DNN latency point | 1 | 402 | 497 k img/s | 1× | 3.7 µJ |
| **DNN throughput point** | 3 | 146 | **1.37 M img/s** | **2.75×** | **2.2 µJ** |
| CNN latency point | 1 | 918 | 218 k img/s | 1× | 9.8 µJ |
| **CNN throughput point** | 4 | 479 | **418 k img/s** | **1.92×** | 11.1 µJ |

As a scaling check before sizing, the lanes were also simulated at the latency point's own
parallelism, which does not fit the chip. B = 2 gave 205 / 466 cycles per image and B = 4
gave 109 / 241. The lanes scale almost linearly when the resources are there.

#### Design points are generated, not hand-edited

`model/hw_config.json` lists every design point (`dnn`, `cnn`, `dnn_tp`, `cnn_tp`), each
with its B, per-layer `p_in`/`p_out` and multiplier mode. `export.py` writes each point's
weight layout and `fpga/mem/<design>_params.svh`, which contains the matching top-level
parameter overrides. The testbench (`-DTP`) and the synthesis wrappers (`fpga/syn/*_tp_top.sv`)
both include that header, so the simulated design and the implemented design cannot drift
apart.

### 5.13 Vivado implementation results

Vivado 2026.1, part `xck26-sfvc784-2LV-c`, out-of-context, 200 MHz constraint,
`synth_design -keep_equivalent_registers`, `opt_design`, `place_design`,
`phys_opt_design`, `route_design`. Script: `fpga/syn/build.tcl`. Full table:
`results/fpga/vivado_results.md`.

| Design point | DSP48E2 | CLB LUTs | FFs | BRAM tiles | WNS / WHS | Power (est.) |
|---|---|---|---|---|---|---|
| DNN latency (B=1) | 513 (41 %) | 13 090 (11 %) | 23 659 (10 %) | 87.5 (61 %) | **+0.173** / +0.025 ns | 1.84 W |
| DNN throughput (B=3) | 1 129 (90 %) | 23 971 (20 %) | 25 765 (11 %) | 81 (56 %) | **+0.013** / +0.031 ns | 3.03 W |
| CNN latency (B=1) | 897 (72 %) | 23 753 (20 %) | 33 284 (14 %) | 30.5 (21 %) | **+0.218** / +0.032 ns | 2.13 W |
| CNN throughput (B=4) | 1 217 (98 %) | 92 753 (79 %) | 72 850 (31 %) | 40 (28 %) | **+0.063** / +0.034 ns | 4.62 W |

All four designs have zero failing setup and hold endpoints. URAM is unused: every weight
fits in BRAM.

---

## 6. CUDA implementation

All kernels are in `gpu/src/`. Every FC kernel computes `Y[M][N] = epilogue(X[M][K] ·
W[N][K]ᵀ)` with INT8 inputs, INT32 accumulation and the same fused bias + requant + ReLU
epilogue (`store_out` in `common.cuh`), so the ladder changes one thing at a time. `bench`
first checks that **every configuration is bit-exact** against `golden.py` on all 10 000
test images, and only then times anything.

```mermaid
flowchart LR
    V0["v0 naive<br/>thread per output<br/>uncoalesced"] -->|"3.4×"| V1["v1 coalesced<br/>Wᵀ, warp reads<br/>32 consecutive B"]
    V1 -->|"1.25×"| V2["v2 smem tiled<br/>32×32 tiles,<br/>32× reuse"]
    V2 -->|"2.7×"| V3["v3 register blocked<br/>4×4 outputs<br/>per thread"]
    V3 -->|"3.5×"| V4["v4 dp4a + int4<br/>4 MACs / instr,<br/>16 B loads, 17-word rows"]
    V4 --> R["40.5× over v0<br/>11.6 TOPS"]
```

### 6.1 GEMM ladder (`gemm.cuh`), used by every FC layer and by im2col convolutions

* **v0 naive (`gemm_v0_naive`).** One thread per output; `threadIdx.x` picks the row of X,
  so the 32 threads of a warp read 32 rows that are K bytes apart: 32 memory transactions
  for 32 useful bytes.
* **v1 memory coalescing (`gemm_v1_coalesced`).** `threadIdx.x` → output column, and the
  weights are stored transposed (`Wᵀ[K][N]`, once at load time). Lane *i* reads
  `Wᵀ[k][n0+i]`, so a warp reads 32 consecutive bytes, one sector; `X[row][k]` is a
  broadcast.
* **v2 shared-memory tiling (`gemm_v2_smem`).** A 32×32 block cooperatively loads 32×32
  tiles of X and Wᵀ into `__shared__` memory, synchronizes, then reuses each byte 32 times.
  The first `__syncthreads()` guarantees the tile is complete before anyone reads it; the
  second keeps fast threads from overwriting a tile that slow threads still read.
* **v3 register blocking (`gemm_v3_regblock`).** A 64×64 output tile per 256-thread
  block, each thread holding a 4×4 sub-tile in registers: 16 MACs per 8 shared-memory loads,
  and 16 independent accumulators for instruction-level parallelism. The A tile is stored
  transposed so the inner-loop reads are broadcasts.
* **v4 vectorized loads + `__dp4a` (`gemm_v4_dp4a`).** Data stays K-contiguous, so four
  consecutive K values form exactly the 32-bit operand of `__dp4a`, which does 4 INT8 MACs
  in one instruction. Loads are 16-byte `int4` vectors. Shared-memory rows are padded to
  **17 words**: with a 16-word stride, the 16 threads reading one column of 16 rows all
  land in banks 0 and 16 (an 8-way conflict); 17 spreads them over 16 banks.
* **Batch-1 path: warp GEMV with shuffles (`gemv_warp`).** At batch 1 a 64×64 tile is 98 %
  empty, so one **warp** computes one output neuron. Lane *l* processes words `l, l+32, …`
  with `__dp4a` (one coalesced 128-byte request per step), and `__shfl_down_sync` folds the
  32 partial sums in 5 steps, with no shared memory and no barrier.
* **Epilogue fusion.** Bias + requant + ReLU run in registers before the INT8 store. The
  `dp4a_unfused` configuration writes INT32 to DRAM and runs a separate kernel instead (4
  bytes written and read back per output, plus a launch), which measures what fusion is worth.

**Measured, DNN fc1 (M = 4096, K = 784, N = 256), RTX 4060 Laptop, median of 3:**

| Variant | Time (ms) | GOP/s | Speedup |
|---|---|---|---|
| v0 naive | 5.738 | 287 | 1× |
| v1 coalesced | 1.669 | 985 | 3.4× |
| v2 smem tiled | 1.340 | 1 227 | 4.3× |
| v3 register blocked | 0.501 | 3 281 | 11.5× |
| **v4 dp4a + int4** | **0.142** | **11 617** | **40.5×** |
| v4 unfused epilogue | 0.158 | 10 405 | 36.3× |
| warp GEMV (the batch-1 kernel) | 1.031 | 1 595 | 5.6× |

### 6.2 Convolution kernels (`conv.cuh`)

| Variant | Kernels per conv layer | DRAM round trips |
|---|---|---|
| c0 `conv3x3_naive` + `maxpool2x2` | 2 | input, pre-pool map (write + read), output |
| c1 `im2col3x3` + GEMM vX + `maxpool2x2` | 3 | + the 9×-inflated patch matrix |
| c1 unfused (`dp4a_unfused`) | 4 | + an INT32 map |
| **c2 `conv3x3_pool_fused`** | **1** | input once, pooled output once |

```mermaid
flowchart LR
    G["global: input image<br/>(read once)"] --> S["shared: zero-padded tile<br/>channels packed 4 per int32<br/>(no border branches)"]
    GW["global: weights"] --> SW["shared: weights re-laid<br/>[tap][c4][cout]<br/>(conflict-free)"]
    S --> T["thread = one pooled output<br/>4 conv results via __dp4a"]
    SW --> T
    T --> E["requant + ReLU each,<br/>keep the max of 4"]
    E --> O["global: pooled INT8<br/>(channel-fastest, coalesced)"]
```

The fused kernel (c2) is the same fusion as the FPGA's conv→pool pipeline: no intermediate
tensor ever reaches DRAM. One block per image means a batch-1 run occupies a single SM, which
sets the CNN's batch-1 latency floor.

**Measured at batch 4096 (conv + ReLU + pool):**

| Variant | conv1 (ms) | Speedup | conv2 (ms) | Speedup |
|---|---|---|---|---|
| naive + pool | 4.737 | 1× | 17.081 | 1× |
| im2col + v1 coalesced | 6.546 | 0.72× | 11.473 | 1.5× |
| im2col + v2 smem tiled | 9.225 | 0.51× | 11.037 | 1.5× |
| im2col + v3 register blocked | 4.565 | 1.0× | 8.296 | 2.1× |
| im2col + v4 dp4a | 4.433 | 1.07× | 5.352 | 3.2× |
| im2col + v4, unfused | 5.065 | 0.93× | 5.807 | 2.9× |
| **fused conv + pool** | **0.371** | **12.8×** | **0.502** | **34.0×** |

**im2col does not pay for conv1.** With one input channel, each patch is 9 bytes padded to
16 and the output has only 16 channels, so the 64×64 GEMM tiles are 75 % empty. Building the
patch matrix costs more than the GEMM saves. On conv2 (144-term patches) the ladder works as
on fc1, and fusion adds another 10.6× on top.

### 6.3 System-level optimizations

* **CUDA Graphs.** At batch 1, a forward pass is 6–9 tiny kernels, and CPU launch overhead
  exceeds the GPU compute time. The pass is captured once and replayed with a single
  `cudaGraphLaunch`, which brings DNN batch-1 latency from 85–130 µs down to 31 µs.
* **Pinned host memory** for the batch-1 run that includes host↔device copies (169 µs /
  173 µs end to end).
* **Batch sweep 1 → 8192** shows where the GPU turns from latency-bound to throughput-bound.

### 6.4 Energy

`bench` samples `nvmlDeviceGetPowerUsage` every 5 ms while replaying a CUDA Graph for 3 s:

| | Batch | Power | Throughput | Energy / image |
|---|---|---|---|---|
| DNN | 1 | 33.6 W | 39.7 k img/s | 878 µJ |
| DNN | 4096 | 52.5 W | 20.7 M img/s | **2.5 µJ** |
| CNN | 1 | 41.2 W | 35.3 k img/s | 1 167 µJ |
| CNN | 4096 | 59.2 W | 3.92 M img/s | **15.2 µJ** |

At batch 1 the GPU still draws 34–41 W while doing almost no work.

---

## 7. Baselines: CPU and PyTorch

A speedup is only meaningful against a fair baseline. All baselines run the same trained
networks, and the INT8 ones run the same integers, bit-exact.

**CPU INT8 (`baselines/cpu_int8/cpu_infer.cpp`)**, which checks itself against `golden.py`
before timing:

| Version | What it does |
|---|---|
| `naive` | direct nested loops, one thread, GCC `-O3 -march=native` (which auto-vectorizes them) |
| `optimized` | im2col per output row, **SIMD INT8 dot products**, register blocking (4 output rows reuse each activation vector), persistent thread pool |

* **x86 AVX2:** `_mm256_maddubs_epi16` multiplies 32 unsigned×signed byte pairs into int16,
  then `_mm256_madd_epi16` widens to int32. This is safe because activations are 7-bit:
  `2·127·127 = 32 258 < 32 767`.
* **ARM NEON (KV260 Cortex-A53):** `vmull_s8` + `vmlal_s8`, then `vpadalq_s16`. The same
  source builds natively on the board for the "FPGA vs the CPU on the same chip" comparison.
* Thread pool: workers sleep on a condition variable, the caller works too. At batch 1,
  one thread is fastest, because waking threads costs more than the work.

**PyTorch FP32 (`baselines/pytorch_bench.py`)**: the trained FP32 model in eager PyTorch on
CPU (1 thread and all threads) and on CUDA, the "no hand-written kernels at all" reference.

**Naive CUDA**: the `naive` configuration of `gpu/bench` isolates the value of kernel
optimization on the same GPU.

---

## 8. FPGA ↔ GPU concept map

| Idea | FPGA (this repo) | GPU (this repo) |
|---|---|---|
| Process many inputs per weight fetch | **image lanes**: one weight word, B images (§5.12) | batching: one weight tile, a whole batch of rows |
| Reuse an operand many times | activation word broadcast to P_OUT lanes | shared-memory tile reused by a block (v2) |
| Wide, efficient memory access | one wide BRAM word = all weights for one cycle | coalesced warp access (v1), `int4` loads (v4) |
| On-chip staging | `act_mem` double buffer, weights resident in BRAM | `__shared__` tiles, re-laid conv weights |
| More MACs per arithmetic unit | 2 INT8 MACs per DSP48E2 | 4 INT8 MACs per `__dp4a` |
| Keep partial sums local | output-stationary lane accumulators | register-blocked 4×4 accumulators |
| Reduction | systolic DSP cascade + adder tree | `__shfl_down_sync` warp reduction |
| Avoid materializing patches | line buffers + 3×3 window | im2col (c1) vs fused shared-memory tile (c2) |
| Fusion | conv → requant → ReLU → pool in one pipeline | one fused kernel + fused GEMM epilogue |
| Avoid conflicts | per-lane weight slices, separate operand registers | 17-word padded rows, re-laid weights |
| Fill the machine | spatial: lanes, layers, DSP + LUT multipliers | temporal + spatial: warps, blocks, SMs |
| Overhead at batch 1 | none: data streams straight in | kernel launches → CUDA Graphs |
| Profiling | on-chip busy / MAC counters | Nsight Compute |

---

## 9. Methodology

1. **Same work.** The same INT8 weights and arithmetic, checked bit-exact on every
   platform against the same reference.
2. **Latency (batch 1).** FPGA: `cyc_first` / 200 MHz, from the first input beat to the
   result. GPU: CUDA Graph replay with the input already on the device (and separately with
   copies). CPU and PyTorch: median of single-image runs.
3. **Throughput.** FPGA: back-to-back images over a 30–32-image run, which includes
   pipeline fill, so it is slightly conservative. GPU: the best configuration and batch size
   (1 → 8192). CPU: the best thread count.
4. **Clock.** Every FPGA design point meets 200 MHz after place-and-route; cycle counts come
   from the bit-exact simulation of that same RTL.
5. **Energy.** GPU: NVML board power at a sustained load. FPGA: Vivado's vectorless power
   estimate at 200 MHz until the board run.
6. **Repeatability.** Laptop numbers are the per-row median of three runs
   (`results/repeat.py`), on AC power with nothing else running. Batch-1 GPU and
   multithreaded CPU timings vary by up to 2–3× between runs; large-batch GPU timings are stable.

---

## 10. Engineering log: what broke and how it was fixed

The CUDA code and the CPU baseline were written in a cloud container without a GPU, then
built and measured on the laptop. The FPGA work started from bit-exact RTL that had never
been through Vivado. Everything below was found by measurement:

| Problem | Symptom | Root cause | Fix |
|---|---|---|---|
| CUDA would not build | `__dp4a` undefined | `CMAKE_CUDA_ARCHITECTURES` defaulted to 52 before the `sm_89` default could apply | set the default before `project()` |
| CUDA would not build on 11.8 | `cudaGraphInstantiate` signature | 3-argument form is CUDA 12 only | `cudaGraphInstantiateWithFlags` |
| Naive CPU baseline 7× too slow | 195 µs vs 26 µs | MSVC does not auto-vectorize the naive loops | build with GCC, as on the KV260 |
| CPU baseline crashed on exit | heap corruption (MinGW) | `thread_local` destructors on pool threads | per-chunk buffer |
| Benchmarks 1.6× slow | GPU and CPU capped | laptop on battery | AC power, median of 3 runs |
| PyTorch "GPU" ran on CPU | `torch.cuda.is_available()` false | pip picked the newer CPU-only wheel | install from the CUDA index only |
| FPGA at 114 MHz, not 200 | WNS −3.78 ns | 8-DSP cascade in one cycle | systolic chain + operand skew |
| Requant used 144 DSPs | 3 DSPs per lane | 32×16 multiply + separate rounding add | 27-bit A·B+C in one DSP |
| argmax critical path | −1.55 ns | 10 sequential compares | pipelined compare tree |
| Last −0.12 ns | DSP input paths | identical registers merged, fanout 16 | `-keep_equivalent_registers` |
| conv1 used 144 DSPs for 72 MACs | utilization report | partial chunk built 7 DSPs adding zero | pad partial chunks with registers |
| "LUT" layers used DSPs; design at 118 % LUTs | utilization report | `if (PACK)` also matched `PACK = 2` | explicit `PACK == 1`, invalid values fail elaboration |

The last entry is a reminder that simulation cannot catch a resource bug. The LUT-mode
simulations had passed because they exercised the DSP path, which computes the same
numbers. Only the utilization report showed it.

---

## 11. How to reproduce

### 11.1 Model (any machine, CPU is fine)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch numpy
cd model
python train.py            # ~1 min DNN + ~1 min CNN on 4 CPU cores
python quantize.py         # INT8 + accuracy/size report
python export.py           # fpga/mem (all design points), gpu/data, test vectors
```

### 11.2 FPGA simulation
Verilator 5 (Linux/WSL):
```bash
fpga/sim/run_sim.sh dnn 32                # latency point, bit-exact, prints perf counters
fpga/sim/run_sim.sh cnn 32 -DSTALL        # with random stalls and back-pressure
fpga/sim/run_sim.sh cnn 16 -DPACK=0       # unpacked-DSP ablation (-DPACK=2: LUT multipliers)
fpga/sim/run_sim.sh dnn 30 -DTP           # DNN throughput point (B=3: images % 3 == 0)
fpga/sim/run_sim.sh cnn 32 -DTP -DSTALL   # CNN throughput point (B=4)
cd fpga && verilator --binary --timing -Wno-fatal -Wno-WIDTH --top-module tb_dot_packed \
    -Mdir sim/build_dot rtl/adder_tree.sv rtl/term_skew.sv rtl/mul_s8u8.sv rtl/dot_packed.sv \
    tb/tb_dot_packed.sv && sim/build_dot/Vtb_dot_packed
```
Vivado XSim (Windows), from `fpga/` so that `mem/` resolves. It gives the same cycle counts
as Verilator:
```bat
rem after <Vivado>\settings64.bat; defines go in an options file because
rem cmd.exe splits "-d N_IMG=32" at the '='
echo -sv -i mem -d N_IMG=32 -d CNN > sim.prj
dir /b /s rtl\*.sv tb\tb_top.sv >> sim.prj
xvlog -f sim.prj && xelab -O3 tb_top -s tb && xsim tb -R
```

### 11.3 FPGA implementation (Vivado 2026.1, KV260 part)
```bash
cd fpga
vivado -mode batch -nojournal -source syn/build.tcl -tclargs dnn_top      # DNN latency point
vivado -mode batch -nojournal -source syn/build.tcl -tclargs dnn_tp_top   # DNN throughput point
vivado -mode batch -nojournal -source syn/build.tcl -tclargs cnn_top      # CNN latency point
vivado -mode batch -nojournal -source syn/build.tcl -tclargs cnn_tp_top   # CNN throughput point
```
Reports land in `fpga/syn/out/<top>/`. Each run takes 30–90 minutes and up to ~9 GB of RAM;
run one at a time on a 16 GB machine.

### 11.4 GPU (CUDA Toolkit ≥ 11.8, CMake ≥ 3.24)
```bash
cd gpu
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/bench --data data --out ../results/gpu
python profile_ncu.py                            # Nsight Compute (Administrator on Windows)
```
Windows with CUDA 11.8 and Visual Studio 2022 17.10+: build from an "x64 Native Tools"
prompt with Ninja and allow the newer host compiler (CUDA 12.4+ needs neither flag):
```bat
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
```

### 11.5 Baselines and the tables
```bash
# CPU INT8 baseline: use GCC (MinGW-w64 on Windows), not MSVC
cd baselines/cpu_int8
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ && cmake --build build
./build/cpu_infer --data ../../gpu/data --out ../../results/cpu

# On the KV260 (Ubuntu, Cortex-A53/NEON)
g++ -O3 -mcpu=cortex-a53 -std=c++17 -pthread cpu_infer.cpp -o cpu_infer
./cpu_infer --data ../../gpu/data --out ../../results/cpu_arm

# PyTorch FP32 baseline; needs a CUDA build of torch for the GPU rows:
# pip install torch --index-url https://download.pytorch.org/whl/cu130
python baselines/pytorch_bench.py

# Median of 3 runs for any benchmark, then all tables
python results/repeat.py --runs 3 --out results/gpu -- gpu/build/bench --data gpu/data
python results/compare.py          # prints markdown, writes results/summary.md
```
Run the laptop benchmarks on AC power with nothing else running.

---

## 12. Roadmap and limitations

* [x] Models trained, quantized to INT8, bit-exact golden reference
* [x] FPGA RTL bit-exact (all design points, with stalls and back-pressure)
* [x] CUDA ladder and baselines measured on the RTX 4060 laptop, bit-exact
* [x] Vivado implementation: all four design points close 200 MHz post-route
* [x] Horizontal scaling with image lanes (2.75× DNN, 1.92× CNN)
* [ ] **KV260 deployment:** AXI4-Lite control (start, num_images, counters), AXI4-Stream
  image input and result output through an AXI DMA, PYNQ host script; then on-board
  latency and **measured power**
* [ ] **KV260 ARM baseline:** `cpu_infer` on the board's Cortex-A53 cores
* [ ] **Nsight Compute profiles** of each ladder step (`profile_ncu.py`)
* [ ] **Pixel parallelism in conv1** (two windows per cycle): the remaining structural
  limit of the latency point

**Limitations:**
* Weights are baked into BRAM at synthesis time. Loading a new model needs a rebuild or a
  weight-load port.
* Activations use one scale per tensor (weights are per channel).
* FPGA power is a Vivado estimate until the board measurement.
* The FPGA throughput points require the image count to be a multiple of B.

---

## 13. References

1. AMD/Xilinx WP486, *Deep Learning with INT8 Optimization on Xilinx Devices*: two INT8 MACs per DSP48E2.
2. B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018: integer requantization `M·2^-n`.
3. J. Sommer et al., *DSP-Packing: Squeezing Low-precision Arithmetic into FPGA DSP Blocks*, arXiv:2203.11028.
4. AMD UG579, *UltraScale Architecture DSP Slice*: DSP48E2 cascade (PCIN/PCOUT), A/B/C/M/P registers.
5. NVIDIA, *CUDA C++ Programming Guide* (coalescing, shared-memory banks, warp shuffle, `__dp4a`, CUDA Graphs) and *Nsight Compute* documentation.
6. MrRoy09, *TinyYOLOv3-FPGA*: KV260 NHWC line-buffer CNN accelerator with fused conv + pool.
