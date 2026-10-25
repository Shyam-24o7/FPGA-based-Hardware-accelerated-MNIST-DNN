# Results summary

CPU: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD  |  GPU: NVIDIA GeForce RTX 4060 Laptop GPU  |  FPGA: KV260 RTL simulation @ 200 MHz


## DNN

| Implementation | Batch-1 latency (µs) | vs CPU naive | vs CPU optimized | vs PyTorch CPU | Best throughput (img/s) | vs CPU optimized |
|---|---|---|---|---|---|---|
| CPU INT8 naive, 1 thread | 26.9 | 1.0x | 0.5x | 6.3x | 37,175 | 0.1x |
| CPU INT8 optimized (SIMD, best thread count) | 13.3 | 2.0x | 1.0x | 12.7x | 316 k | 1.0x |
| KV260 ARM A53 INT8 optimized | - | - | - | - | - | - |
| PyTorch FP32 CPU | 169 | 0.2x | 0.1x | 1.0x | 176 k | 0.6x |
| PyTorch FP32 GPU | 832 | 0.0x | 0.0x | 0.2x | 6,149 k | 19.5x |
| CUDA INT8 naive kernels | 116 | 0.2x | 0.1x | 1.5x | 503 k | 1.6x |
| CUDA INT8 optimized (best kernel + CUDA Graph) | 31.0 | 0.9x | 0.4x | 5.4x | 24,289 k | 76.9x |
| FPGA KV260, latency point (B=1) | 3.4 | 7.8x | 3.9x | 49.1x | 497 k | 1.6x |
| FPGA KV260, throughput point (image lanes) | 4.2 | 6.3x | 3.1x | 39.8x | 1,368 k | 4.3x |

## CNN

| Implementation | Batch-1 latency (µs) | vs CPU naive | vs CPU optimized | vs PyTorch CPU | Best throughput (img/s) | vs CPU optimized |
|---|---|---|---|---|---|---|
| CPU INT8 naive, 1 thread | 2,251 | 1.0x | 0.1x | 0.4x | 491 | 0.0x |
| CPU INT8 optimized (SIMD, best thread count) | 318 | 7.1x | 1.0x | 2.6x | 23,418 | 1.0x |
| KV260 ARM A53 INT8 optimized | - | - | - | - | - | - |
| PyTorch FP32 CPU | 818 | 2.8x | 0.4x | 1.0x | 6,647 | 0.3x |
| PyTorch FP32 GPU | 1,740 | 1.3x | 0.2x | 0.5x | 406 k | 17.4x |
| CUDA INT8 naive kernels | 271 | 8.3x | 1.2x | 3.0x | 167 k | 7.1x |
| CUDA INT8 optimized (best kernel + CUDA Graph) | 25.0 | 89.9x | 12.7x | 32.7x | 3,952 k | 168.8x |
| FPGA KV260, latency point (B=1) | 7.3 | 308.2x | 43.5x | 112.0x | 218 k | 9.3x |
| FPGA KV260, throughput point (image lanes) | 17.6 | 127.7x | 18.0x | 46.4x | 418 k | 17.8x |

## CUDA optimization ladder (batch from gpu/bench)

| Layer | Variant | ms | GOP/s | Speedup vs naive |
|---|---|---|---|---|
| dnn fc1 | v0_naive | 5.738 | 287 | 1.0x |
| dnn fc1 | v1_coalesced | 1.669 | 985 | 3.4x |
| dnn fc1 | v2_smem_tiled | 1.340 | 1227 | 4.3x |
| dnn fc1 | v3_register_blocked | 0.501 | 3281 | 11.5x |
| dnn fc1 | v4_dp4a_vectorized | 0.142 | 11617 | 40.5x |
| dnn fc1 | warp_gemv_shuffle | 1.031 | 1595 | 5.6x |
| dnn fc1 | v4_unfused_epilogue | 0.158 | 10405 | 36.3x |
| cnn conv1 | naive | 4.737 | 195 | 1.0x |
| cnn conv1 | coalesced | 6.546 | 141 | 0.7x |
| cnn conv1 | smem_tiled | 9.225 | 100 | 0.5x |
| cnn conv1 | register_blocked | 4.565 | 203 | 1.0x |
| cnn conv1 | dp4a | 4.433 | 209 | 1.0x |
| cnn conv1 | dp4a_unfused | 5.065 | 183 | 0.9x |
| cnn conv1 | fused | 0.371 | 2492 | 13.1x |
| cnn conv2 | naive | 17.081 | 433 | 1.0x |
| cnn conv2 | coalesced | 11.473 | 645 | 1.5x |
| cnn conv2 | smem_tiled | 11.037 | 670 | 1.5x |
| cnn conv2 | register_blocked | 8.296 | 892 | 2.1x |
| cnn conv2 | dp4a | 5.352 | 1382 | 3.2x |
| cnn conv2 | dp4a_unfused | 5.807 | 1274 | 2.9x |
| cnn conv2 | fused | 0.502 | 14753 | 34.1x |
