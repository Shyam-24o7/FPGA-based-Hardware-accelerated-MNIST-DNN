# Results summary

CPU: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD  |  GPU: GPU  |  FPGA: KV260 RTL simulation @ 200 MHz


## DNN

| Implementation | Batch-1 latency (µs) | vs CPU naive | vs CPU optimized | vs PyTorch CPU | Best throughput (img/s) | vs CPU optimized |
|---|---|---|---|---|---|---|
| CPU INT8 naive, 1 thread | 26.2 | 1.0x | 0.5x | - | 38,168 | 0.2x |
| CPU INT8 optimized (SIMD, best thread count) | 12.7 | 2.1x | 1.0x | - | 183 k | 1.0x |
| KV260 ARM A53 INT8 optimized | - | - | - | - | - | - |
| PyTorch FP32 CPU | - | - | - | - | - | - |
| PyTorch FP32 GPU | - | - | - | - | - | - |
| CUDA INT8 naive kernels | 132 | 0.2x | 0.1x | - | 509 k | 2.8x |
| CUDA INT8 optimized (best kernel + CUDA Graph) | 27.3 | 1.0x | 0.5x | - | 24,103 k | 131.9x |
| FPGA KV260 (this design) | 3.3 | 8.0x | 3.9x | - | 498 k | 2.7x |

## CNN

| Implementation | Batch-1 latency (µs) | vs CPU naive | vs CPU optimized | vs PyTorch CPU | Best throughput (img/s) | vs CPU optimized |
|---|---|---|---|---|---|---|
| CPU INT8 naive, 1 thread | 2,508 | 1.0x | 0.1x | - | 549 | 0.0x |
| CPU INT8 optimized (SIMD, best thread count) | 321 | 7.8x | 1.0x | - | 19,593 | 1.0x |
| KV260 ARM A53 INT8 optimized | - | - | - | - | - | - |
| PyTorch FP32 CPU | - | - | - | - | - | - |
| PyTorch FP32 GPU | - | - | - | - | - | - |
| CUDA INT8 naive kernels | 152 | 16.5x | 2.1x | - | 163 k | 8.3x |
| CUDA INT8 optimized (best kernel + CUDA Graph) | 27.0 | 93.0x | 11.9x | - | 4,692 k | 239.5x |
| FPGA KV260 (this design) | 7.1 | 352.7x | 45.2x | - | 218 k | 11.1x |

## CUDA optimization ladder (batch from gpu/bench)

| Layer | Variant | ms | GOP/s | Speedup vs naive |
|---|---|---|---|---|
| dnn fc1 | v0_naive | 5.873 | 280 | 1.0x |
| dnn fc1 | v1_coalesced | 1.708 | 963 | 3.4x |
| dnn fc1 | v2_smem_tiled | 1.355 | 1214 | 4.3x |
| dnn fc1 | v3_register_blocked | 0.496 | 3313 | 11.8x |
| dnn fc1 | v4_dp4a_vectorized | 0.140 | 11750 | 42.0x |
| dnn fc1 | warp_gemv_shuffle | 0.966 | 1702 | 6.1x |
| dnn fc1 | v4_unfused_epilogue | 0.156 | 10555 | 37.7x |
| cnn conv1 | naive | 4.363 | 212 | 1.0x |
| cnn conv1 | coalesced | 6.050 | 153 | 0.7x |
| cnn conv1 | smem_tiled | 9.299 | 99 | 0.5x |
| cnn conv1 | register_blocked | 4.931 | 188 | 0.9x |
| cnn conv1 | dp4a | 4.623 | 200 | 0.9x |
| cnn conv1 | dp4a_unfused | 5.328 | 174 | 0.8x |
| cnn conv1 | fused | 0.347 | 2663 | 12.6x |
| cnn conv2 | naive | 18.119 | 408 | 1.0x |
| cnn conv2 | coalesced | 11.945 | 619 | 1.5x |
| cnn conv2 | smem_tiled | 10.778 | 686 | 1.7x |
| cnn conv2 | register_blocked | 7.877 | 939 | 2.3x |
| cnn conv2 | dp4a | 4.995 | 1481 | 3.6x |
| cnn conv2 | dp4a_unfused | 5.405 | 1369 | 3.4x |
| cnn conv2 | fused | 0.425 | 17389 | 42.6x |
