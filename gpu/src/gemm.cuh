// INT8 GEMM optimisation ladder for the fully-connected layers.
//
//   Y[M][N] = epilogue( X[M][K] * W[N][K]^T )      M = batch (or B*H*W for im2col)
//
// Every version uses the same fused epilogue (bias + requant + ReLU), so the
// ladder isolates one optimisation per step:
//
//   v0  naive          thread -> one output, threads of a warp walk different
//                      rows of X (stride K): uncoalesced
//   v1  coalesced      thread -> output column, reads W^T[k][n]: the 32 lanes
//                      of a warp touch 32 consecutive bytes (one transaction)
//   v2  smem tiled     32x32 block tiles staged in shared memory: each byte
//                      fetched from DRAM is reused 32 times
//   v3  register block 64x64 tile per block, 4x4 outputs per thread held in
//                      registers: 16 MACs per 8 shared-memory loads
//   v4  dp4a           v3 + 16-byte vector loads + __dp4a (4 INT8 MACs per
//                      instruction) on K-packed tiles, padded against bank
//                      conflicts
//   gemv_warp          batch-1 path: one warp per output, coalesced char4
//                      loads, warp-shuffle reduction
#pragma once

#include "common.cuh"

enum class Gemm { V0_Naive, V1_Coalesced, V2_SmemTiled, V3_RegBlocked, V4_Dp4a, WarpGemv };

inline const char* gemm_name(Gemm g) {
    switch (g) {
        case Gemm::V0_Naive:      return "v0_naive";
        case Gemm::V1_Coalesced:  return "v1_coalesced";
        case Gemm::V2_SmemTiled:  return "v2_smem_tiled";
        case Gemm::V3_RegBlocked: return "v3_register_blocked";
        case Gemm::V4_Dp4a:       return "v4_dp4a_vectorized";
        case Gemm::WarpGemv:      return "warp_gemv_shuffle";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// v0: naive. threadIdx.x -> row of X. A warp reads X[row..row+31][k], 32
// addresses K bytes apart = 32 separate memory transactions per load.
// ---------------------------------------------------------------------------
template <Epi E>
__global__ void gemm_v0_naive(const int8_t* __restrict__ X, const int8_t* __restrict__ W, int K,
                              QLayer L, int M, int8_t* yq, int32_t* yl) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int n   = blockIdx.y;
    if (row >= M) return;
    int32_t acc = 0;
    for (int k = 0; k < K; ++k)
        acc += (int32_t)X[(size_t)row * K + k] * (int32_t)W[(size_t)n * K + k];
    store_out<E>(acc, row, n, L.N, L, yq, yl);
}

// ---------------------------------------------------------------------------
// v1: coalesced. threadIdx.x -> output column n and the weights are stored
// transposed (W^T[k][n]) so a warp's 32 lanes read 32 consecutive bytes.
// X[row][k] is the same address for the whole warp (a broadcast).
// ---------------------------------------------------------------------------
template <Epi E>
__global__ void gemm_v1_coalesced(const int8_t* __restrict__ X, const int8_t* __restrict__ Wt, int K,
                                  QLayer L, int M, int8_t* yq, int32_t* yl) {
    int n   = blockIdx.y * blockDim.x + threadIdx.x;
    int row = blockIdx.x;                      // large M on grid.x (no 65535 limit)
    if (n >= L.N || row >= M) return;
    const int8_t* x = X + (size_t)row * K;
    int32_t acc = 0;
    for (int k = 0; k < K; ++k)
        acc += (int32_t)x[k] * (int32_t)Wt[(size_t)k * L.N + n];
    store_out<E>(acc, row, n, L.N, L, yq, yl);
}

// ---------------------------------------------------------------------------
// v2: shared-memory tiling. A 32x32 block cooperatively loads a 32x32 tile of
// X and of W^T (both loads coalesced), synchronises, and every thread then
// reads 32 values of each from shared memory. Global traffic drops ~32x.
// ---------------------------------------------------------------------------
constexpr int T2 = 32;

template <Epi E>
__global__ void gemm_v2_smem(const int8_t* __restrict__ X, const int8_t* __restrict__ Wt, int K,
                             QLayer L, int M, int8_t* yq, int32_t* yl) {
    __shared__ int32_t xs[T2][T2];
    __shared__ int32_t ws[T2][T2];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.x * T2 + ty;
    const int n   = blockIdx.y * T2 + tx;
    int32_t acc = 0;
    for (int k0 = 0; k0 < K; k0 += T2) {
        int kx = k0 + tx, ky = k0 + ty;
        xs[ty][tx] = (row < M && kx < K) ? X[(size_t)row * K + kx] : 0;
        ws[ty][tx] = (ky < K && n < L.N) ? Wt[(size_t)ky * L.N + n] : 0;
        __syncthreads();                      // tile fully loaded
#pragma unroll
        for (int kk = 0; kk < T2; ++kk) acc += xs[ty][kk] * ws[kk][tx];
        __syncthreads();                      // everyone done before overwrite
    }
    if (row < M && n < L.N) store_out<E>(acc, row, n, L.N, L, yq, yl);
}

// ---------------------------------------------------------------------------
// v3: register blocking. Block tile 64x64, K step 16, 256 threads; thread
// (tx,ty) owns rows ty+16i and columns tx+16j (i,j < 4) so each value read
// from shared memory is used 4 times from a register.
// ---------------------------------------------------------------------------
constexpr int BM3 = 64, BN3 = 64, BK3 = 16;

template <Epi E>
__global__ void __launch_bounds__(256)
gemm_v3_regblock(const int8_t* __restrict__ X, const int8_t* __restrict__ Wt, int K,
                 QLayer L, int M, int8_t* yq, int32_t* yl) {
    __shared__ int32_t as[BK3][BM3 + 1];
    __shared__ int32_t bs[BK3][BN3];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16, tid = threadIdx.x;
    const int row0 = blockIdx.x * BM3, n0 = blockIdx.y * BN3;
    int32_t acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK3) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int e  = tid + 256 * r;
            int ar = e / BK3, ak = e % BK3;               // X tile: 16 consecutive k per row
            int gr = row0 + ar, gk = k0 + ak;
            as[ak][ar] = (gr < M && gk < K) ? X[(size_t)gr * K + gk] : 0;
            int bk = e / BN3, bn = e % BN3;               // W^T tile: 64 consecutive n
            int gk2 = k0 + bk, gn = n0 + bn;
            bs[bk][bn] = (gk2 < K && gn < L.N) ? Wt[(size_t)gk2 * L.N + gn] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK3; ++kk) {
            int32_t a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = as[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row = row0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (row < M && n < L.N) store_out<E>(acc[i][j], row, n, L.N, L, yq, yl);
        }
}

// ---------------------------------------------------------------------------
// v4: dp4a. Same 64x64 register-blocked tile, but
//   * operands stay K-contiguous (X[M][K], W[N][K]) so 4 consecutive K values
//     pack into one 32-bit word, the input format of __dp4a
//   * global loads are 16-byte int4 vectors (4x fewer load instructions)
//   * shared rows are padded to 17 words: 16 threads reading 16 different
//     rows of the same column hit 16 different banks (stride 16 would put
//     them all in 2 banks, an 8-way conflict)
//   * __dp4a(a, b, c) = c + sum of 4 int8 products, 4 MACs per instruction
// Requires K % 16 == 0 and 16-byte aligned rows (true for every layer here).
// ---------------------------------------------------------------------------
constexpr int BM4 = 64, BN4 = 64, BK4 = 64;      // BK4 in bytes
constexpr int KW4 = BK4 / 4;                      // 16 packed words per row
constexpr int LD4 = KW4 + 1;                      // padded row stride

template <Epi E>
__global__ void __launch_bounds__(256)
gemm_v4_dp4a(const int8_t* __restrict__ X, const int8_t* __restrict__ W, int K,
             QLayer L, int M, int8_t* yq, int32_t* yl) {
    __shared__ int32_t as[BM4 * LD4];
    __shared__ int32_t bs[BN4 * LD4];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16, tid = threadIdx.x;
    const int row0 = blockIdx.x * BM4, n0 = blockIdx.y * BN4;
    const int lr = tid / 4, lq = tid % 4;        // load: row 0..63, 16-byte quarter 0..3
    int32_t acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK4) {
        const int gk = k0 + lq * 16;
        int4 xv = make_int4(0, 0, 0, 0), wv = make_int4(0, 0, 0, 0);
        if (row0 + lr < M && gk < K) xv = *reinterpret_cast<const int4*>(X + (size_t)(row0 + lr) * K + gk);
        if (n0 + lr < L.N && gk < K) wv = *reinterpret_cast<const int4*>(W + (size_t)(n0 + lr) * K + gk);
        int32_t* ap = &as[lr * LD4 + lq * 4];
        int32_t* bp = &bs[lr * LD4 + lq * 4];
        ap[0] = xv.x; ap[1] = xv.y; ap[2] = xv.z; ap[3] = xv.w;
        bp[0] = wv.x; bp[1] = wv.y; bp[2] = wv.z; bp[3] = wv.w;
        __syncthreads();
#pragma unroll
        for (int kw = 0; kw < KW4; ++kw) {
            int32_t a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = as[(ty + 16 * i) * LD4 + kw];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = bs[(tx + 16 * j) * LD4 + kw];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row = row0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (row < M && n < L.N) store_out<E>(acc[i][j], row, n, L.N, L, yq, yl);
        }
}

// ---------------------------------------------------------------------------
// Batch-1 path: one warp per output neuron. Lane l reads words l, l+32, ...
// of the row (32 lanes x 4 bytes = one 128-byte coalesced request per step),
// then __shfl_down_sync folds the 32 partial sums in 5 steps without shared
// memory. n is uniform across the warp, so the early return never diverges.
// ---------------------------------------------------------------------------
template <Epi E>
__global__ void gemv_warp(const int8_t* __restrict__ X, const int8_t* __restrict__ W, int K,
                          QLayer L, int M, int8_t* yq, int32_t* yl) {
    const int lane = threadIdx.x & 31;
    const int n    = (blockIdx.y * blockDim.x + threadIdx.x) >> 5;
    const int row  = blockIdx.x;
    if (n >= L.N || row >= M) return;
    const int32_t* x4 = reinterpret_cast<const int32_t*>(X + (size_t)row * K);
    const int32_t* w4 = reinterpret_cast<const int32_t*>(W + (size_t)n * K);
    int32_t acc = 0;
    for (int k = lane; k < K / 4; k += 32) acc = __dp4a(x4[k], w4[k], acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) store_out<E>(acc, row, n, L.N, L, yq, yl);
}

// Unfused ablation: the epilogue as its own kernel over an int32 tensor.
__global__ void bias_requant_kernel(const int32_t* __restrict__ acc, QLayer L, int M, int8_t* yq) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * L.N) return;
    int n = (int)(i % L.N);
    yq[i] = requant(acc[i] + L.bias[n], L.m[n], L.sh[n]);
}

// ---------------------------------------------------------------------------
// Launcher. W is [N][K]; Wt is its [K][N] transpose (v1-v3 only).
// ---------------------------------------------------------------------------
template <Epi E>
void gemm(Gemm v, const int8_t* X, const int8_t* W, const int8_t* Wt, int K, const QLayer& L, int M,
          int8_t* yq, int32_t* yl, cudaStream_t s) {
    switch (v) {
        case Gemm::V0_Naive:
            gemm_v0_naive<E><<<dim3(ceil_div(M, 128), L.N), 128, 0, s>>>(X, W, K, L, M, yq, yl);
            break;
        case Gemm::V1_Coalesced:
            gemm_v1_coalesced<E><<<dim3(M, ceil_div(L.N, 128)), 128, 0, s>>>(X, Wt, K, L, M, yq, yl);
            break;
        case Gemm::V2_SmemTiled:
            gemm_v2_smem<E><<<dim3(ceil_div(M, T2), ceil_div(L.N, T2)), dim3(T2, T2), 0, s>>>(X, Wt, K, L, M, yq, yl);
            break;
        case Gemm::V3_RegBlocked:
            gemm_v3_regblock<E><<<dim3(ceil_div(M, BM3), ceil_div(L.N, BN3)), 256, 0, s>>>(X, Wt, K, L, M, yq, yl);
            break;
        case Gemm::V4_Dp4a:
            gemm_v4_dp4a<E><<<dim3(ceil_div(M, BM4), ceil_div(L.N, BN4)), 256, 0, s>>>(X, W, K, L, M, yq, yl);
            break;
        case Gemm::WarpGemv:
            gemv_warp<E><<<dim3(M, ceil_div(L.N, 8)), 256, 0, s>>>(X, W, K, L, M, yq, yl);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}
