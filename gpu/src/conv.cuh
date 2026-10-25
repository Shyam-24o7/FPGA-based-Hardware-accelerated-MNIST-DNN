// INT8 3x3 convolution kernels (stride 1, zero padding 1, NHWC).
//
//   c0  naive          one thread per output element, direct 3x3xCin loop,
//                      separate max-pool kernel
//   c1  im2col + GEMM  materialise the [B*H*W][9*Cin] patch matrix, run any
//                      GEMM from gemm.cuh on it, separate max-pool kernel
//   c2  fused          one block per image: padded input tile and weights in
//                      shared memory, __dp4a over channels, and
//                      bias + requant + ReLU + 2x2 max-pool in the same kernel.
//                      No int32 or pre-pool feature map ever reaches DRAM.
#pragma once

#include "common.cuh"

// ---------------------------------------------------------------------------
// c0: naive direct convolution with fused requant (pool is separate)
// ---------------------------------------------------------------------------
__global__ void conv3x3_naive(const int8_t* __restrict__ in, QLayer L, int B, int8_t* __restrict__ out) {
    const int H = L.h, W = L.wdt, Cin = L.cin, Cout = L.N;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * H * W * Cout) return;
    int co = (int)(idx % Cout);
    size_t p = idx / Cout;
    int x = (int)(p % W); p /= W;
    int y = (int)(p % H);
    int b = (int)(p / H);
    int32_t acc = 0;
    for (int ky = 0; ky < 3; ++ky)
        for (int kx = 0; kx < 3; ++kx) {
            int iy = y + ky - 1, ix = x + kx - 1;
            if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
            const int8_t* ip = in + (((size_t)b * H + iy) * W + ix) * Cin;
            const int8_t* wp = L.w + ((size_t)(co * 3 + ky) * 3 + kx) * Cin;
            for (int ci = 0; ci < Cin; ++ci) acc += (int32_t)ip[ci] * (int32_t)wp[ci];
        }
    out[idx] = requant(acc + L.bias[co], L.m[co], L.sh[co]);
}

// 2x2 stride-2 max pool, NHWC int8 (values are post-ReLU, >= 0)
__global__ void maxpool2x2(const int8_t* __restrict__ in, int B, int H, int W, int C, int8_t* __restrict__ out) {
    const int PH = H / 2, PW = W / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * PH * PW * C) return;
    int c = (int)(idx % C);
    size_t p = idx / C;
    int px = (int)(p % PW); p /= PW;
    int py = (int)(p % PH);
    int b  = (int)(p / PH);
    const int8_t* base = in + (((size_t)b * H + 2 * py) * W + 2 * px) * C + c;
    int v = base[0];
    v = max(v, (int)base[C]);
    v = max(v, (int)base[(size_t)W * C]);
    v = max(v, (int)base[(size_t)W * C + C]);
    out[idx] = (int8_t)v;
}

// ---------------------------------------------------------------------------
// c1: im2col. Row r = (b, y, x) holds the 3x3xCin patch, column k = t*Cin+ci
// (t = ky*3+kx), zero for padding and for the k >= 9*Cin tail up to Kp.
// Consecutive threads write consecutive bytes (coalesced).
// ---------------------------------------------------------------------------
__global__ void im2col3x3(const int8_t* __restrict__ in, int B, int H, int W, int Cin, int Kp,
                          int8_t* __restrict__ col) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * H * W * Kp) return;
    int k = (int)(idx % Kp);
    size_t p = idx / Kp;
    int x = (int)(p % W); p /= W;
    int y = (int)(p % H);
    int b = (int)(p / H);
    int8_t v = 0;
    if (k < 9 * Cin) {
        int t = k / Cin, ci = k % Cin;
        int iy = y + t / 3 - 1, ix = x + t % 3 - 1;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) v = in[(((size_t)b * H + iy) * W + ix) * Cin + ci];
    }
    col[idx] = v;
}

// ---------------------------------------------------------------------------
// c2: fused conv3x3 + bias + requant + ReLU + maxpool2x2.
//
// One block per image. Shared memory holds
//   s_in [(H+2)*(W+2)*C4]  zero-padded input, channels packed 4 per int32
//                          (Cin = 1 is padded to 4 zero channels, so one code
//                          path covers both layers and no thread ever
//                          branches on a border: the halo is real zeros)
//   s_w  [9][C4][COUT]     weights re-laid so the 32 lanes of a warp, which
//                          handle consecutive output channels, read 32
//                          consecutive words (no bank conflicts). The
//                          natural [COUT][9*Cin] layout would make them
//                          stride 9*Cin bytes apart.
// Each thread produces one pooled output: 4 conv results via __dp4a,
// requantize each, keep the max. Output index (py, px, co) is co-fastest,
// so the final stores are coalesced.
// ---------------------------------------------------------------------------
template <int H, int W, int CINP, int COUT>
__global__ void __launch_bounds__(256)
conv3x3_pool_fused(const int8_t* __restrict__ in, QLayer L, int8_t* __restrict__ out) {
    constexpr int HP = H + 2, WP = W + 2, C4 = CINP / 4;
    constexpr int PH = H / 2, PW = W / 2;
    __shared__ int32_t s_in[HP * WP * C4];
    __shared__ int32_t s_w[9 * C4 * COUT];
    __shared__ int32_t s_b[COUT], s_m[COUT], s_sh[COUT];

    const int cin = L.cin;
    const int8_t* img = in + (size_t)blockIdx.x * H * W * cin;

    for (int i = threadIdx.x; i < HP * WP * C4; i += blockDim.x) {
        int c4 = i % C4, p = i / C4;
        int iy = p / WP - 1, ix = p % WP - 1;
        uint32_t u = 0;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            const int8_t* px = img + ((size_t)iy * W + ix) * cin + c4 * 4;
            if (cin % 4 == 0) {
                u = *reinterpret_cast<const uint32_t*>(px);
            } else {
                for (int j = 0; j < 4 && c4 * 4 + j < cin; ++j) u |= (uint32_t)(uint8_t)px[j] << (8 * j);
            }
        }
        s_in[i] = (int32_t)u;
    }
    for (int i = threadIdx.x; i < 9 * C4 * COUT; i += blockDim.x) {
        int co = i % COUT, r = i / COUT;
        int c4 = r % C4, t = r / C4;
        uint32_t u = 0;
        for (int j = 0; j < 4; ++j) {
            int ci = c4 * 4 + j;
            if (ci < cin) u |= (uint32_t)(uint8_t)L.w[((size_t)co * 9 + t) * cin + ci] << (8 * j);
        }
        s_w[i] = (int32_t)u;
    }
    for (int i = threadIdx.x; i < COUT; i += blockDim.x) {
        s_b[i] = L.bias[i];
        s_m[i] = L.m[i];
        s_sh[i] = L.sh[i];
    }
    __syncthreads();

    int8_t* dst = out + (size_t)blockIdx.x * PH * PW * COUT;
    for (int o = threadIdx.x; o < PH * PW * COUT; o += blockDim.x) {
        const int co = o % COUT, p = o / COUT;
        const int px = p % PW, py = p / PW;
        int best = 0;                                   // ReLU outputs are >= 0
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int y = 2 * py + (d >> 1), x = 2 * px + (d & 1);
            int32_t acc = 0;
#pragma unroll
            for (int t = 0; t < 9; ++t) {
                const int32_t* ip = &s_in[((y + t / 3) * WP + (x + t % 3)) * C4];
                const int32_t* wp = &s_w[t * C4 * COUT + co];
#pragma unroll
                for (int c4 = 0; c4 < C4; ++c4) acc = __dp4a(ip[c4], wp[c4 * COUT], acc);
            }
            best = max(best, (int)requant(acc + s_b[co], s_m[co], s_sh[co]));
        }
        dst[o] = (int8_t)best;
    }
}
