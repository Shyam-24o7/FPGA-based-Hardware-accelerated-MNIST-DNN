// Shared types and the integer epilogue, bit-exact with model/golden.py.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_), \
                    __FILE__, __LINE__);                                          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

// How a kernel finishes an output element.
enum class Epi {
    Requant,  // + bias, requantize, ReLU -> int8 activation   (hidden layers)
    Logits,   // + bias -> int32 logits                         (last layer)
    Raw       // int32 accumulator only (unfused ablation; bias added later)
};

// One quantized layer on the device. Weights are K-contiguous: fc [N][K],
// conv [Cout][3][3][Cin]. wt is the [K][N] transpose used by the
// coalesced / tiled FP-style kernels; w_pad is the conv weight matrix with
// K padded for im2col.
struct QLayer {
    int8_t*  w     = nullptr;
    int8_t*  wt    = nullptr;
    int8_t*  w_pad = nullptr;
    int32_t* bias  = nullptr;
    int32_t* m     = nullptr;
    int32_t* sh    = nullptr;
    int K = 0, N = 0;          // fc: K inputs, N outputs. conv: K = 9*Cin, N = Cout
    int Kp = 0;                // conv: 9*Cin rounded up to 16 (im2col width)
    int cin = 0, h = 0, wdt = 0;
};

// y = clamp((acc * M + 2^(sh-1)) >> sh, 0, 127)
__device__ __forceinline__ int8_t requant(int32_t acc, int32_t m, int32_t sh) {
    long long y = ((long long)acc * m + (1LL << (sh - 1))) >> sh;
    y = y < 0 ? 0 : (y > 127 ? 127 : y);
    return (int8_t)y;
}

template <Epi E>
__device__ __forceinline__ void store_out(int32_t acc, int row, int n, int N, const QLayer& L,
                                          int8_t* yq, int32_t* yl) {
    if (E == Epi::Requant)
        yq[(size_t)row * N + n] = requant(acc + L.bias[n], L.m[n], L.sh[n]);
    else if (E == Epi::Logits)
        yl[(size_t)row * N + n] = acc + L.bias[n];
    else
        yl[(size_t)row * N + n] = acc;
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
