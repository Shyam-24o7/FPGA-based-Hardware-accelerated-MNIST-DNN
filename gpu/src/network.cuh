// DNN and CNN forward passes built from the kernels in gemm.cuh / conv.cuh.
//
// A Cfg picks one rung of the optimisation ladder for the whole network:
//   Naive .. Dp4a   FC layers use the matching GEMM; convs use direct conv
//                   (Naive) or im2col + that GEMM, then a separate pool
//   Dp4aUnfused     v4 GEMM writes int32, epilogue and pool are separate
//                   kernels (the fusion ablation)
//   Fused           fused conv+requant+ReLU+pool kernels, v4 GEMM for FC
//   FusedGemv       Fused, but FC layers use the warp-shuffle GEMV (batch 1)
#pragma once

#include <string>
#include <vector>

#include "common.cuh"
#include "conv.cuh"
#include "gemm.cuh"

enum class Cfg { Naive, Coalesced, SmemTiled, RegBlocked, Dp4a, Dp4aUnfused, Fused, FusedGemv };
static const Cfg kAllCfgs[] = {Cfg::Naive, Cfg::Coalesced, Cfg::SmemTiled, Cfg::RegBlocked,
                               Cfg::Dp4a, Cfg::Dp4aUnfused, Cfg::Fused, Cfg::FusedGemv};

inline const char* cfg_name(Cfg c) {
    switch (c) {
        case Cfg::Naive:       return "naive";
        case Cfg::Coalesced:   return "coalesced";
        case Cfg::SmemTiled:   return "smem_tiled";
        case Cfg::RegBlocked:  return "register_blocked";
        case Cfg::Dp4a:        return "dp4a";
        case Cfg::Dp4aUnfused: return "dp4a_unfused";
        case Cfg::Fused:       return "fused";
        case Cfg::FusedGemv:   return "fused_warp_gemv";
    }
    return "?";
}

inline Gemm gemm_for(Cfg c) {
    switch (c) {
        case Cfg::Naive:      return Gemm::V0_Naive;
        case Cfg::Coalesced:  return Gemm::V1_Coalesced;
        case Cfg::SmemTiled:  return Gemm::V2_SmemTiled;
        case Cfg::RegBlocked: return Gemm::V3_RegBlocked;
        case Cfg::FusedGemv:  return Gemm::WarpGemv;
        default:              return Gemm::V4_Dp4a;
    }
}

struct Model {
    std::string name;
    bool cnn = false;
    std::vector<QLayer> layers;   // dnn: fc1 fc2 fc3   cnn: conv1 conv2 fc1 fc2
};

// Device scratch sized for max_batch images.
struct Workspace {
    int max_batch = 0;
    int8_t*  in = nullptr;        // [B][784] uint8 pixels >> 1
    int8_t*  a = nullptr;
    int8_t*  b = nullptr;
    int8_t*  c = nullptr;
    int8_t*  col = nullptr;       // im2col matrix
    int32_t* raw = nullptr;       // unfused int32 accumulators
    int32_t* logits = nullptr;    // [B][10]
    int32_t* pred = nullptr;      // [B]

    void alloc(int B) {
        max_batch = B;
        const size_t act = (size_t)B * 28 * 28 * 16;          // largest activation (conv1 pre-pool)
        CUDA_CHECK(cudaMalloc(&in, (size_t)B * 784));
        CUDA_CHECK(cudaMalloc(&a, act));
        CUDA_CHECK(cudaMalloc(&b, act));
        CUDA_CHECK(cudaMalloc(&c, act));
        CUDA_CHECK(cudaMalloc(&col, (size_t)B * 14 * 14 * 144)); // conv2 im2col (largest)
        CUDA_CHECK(cudaMalloc(&raw, act * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&logits, (size_t)B * 10 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&pred, (size_t)B * sizeof(int32_t)));
    }
    void free_all() {
        for (void* p : {(void*)in, (void*)a, (void*)b, (void*)c, (void*)col, (void*)raw, (void*)logits, (void*)pred})
            cudaFree(p);
    }
};

// uint8 pixels -> 7-bit activations (pixel >> 1), as the FPGA input stage does
__global__ void preprocess(const uint8_t* __restrict__ px, int n, int8_t* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (int8_t)(px[i] >> 1);
}

__global__ void argmax10(const int32_t* __restrict__ logits, int B, int32_t* __restrict__ pred) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int32_t* l = logits + (size_t)b * 10;
    int best = 0;
    for (int i = 1; i < 10; ++i)
        if (l[i] > l[best]) best = i;
    pred[b] = best;
}

inline void fc_layer(Cfg cfg, const QLayer& L, const int8_t* x, int M, bool last, Workspace& ws,
                     int8_t* out, cudaStream_t s) {
    const Gemm g = gemm_for(cfg);
    if (last) {
        gemm<Epi::Logits>(g, x, L.w, L.wt, L.K, L, M, nullptr, ws.logits, s);
    } else if (cfg == Cfg::Dp4aUnfused) {
        gemm<Epi::Raw>(Gemm::V4_Dp4a, x, L.w, L.wt, L.K, L, M, nullptr, ws.raw, s);
        bias_requant_kernel<<<ceil_div(M * L.N, 256), 256, 0, s>>>(ws.raw, L, M, out);
    } else {
        gemm<Epi::Requant>(g, x, L.w, L.wt, L.K, L, M, out, nullptr, s);
    }
}

// conv + ReLU + pool: x [B][H][W][Cin] -> out [B][H/2][W/2][Cout]; tmp holds the pre-pool map
inline void conv_layer(Cfg cfg, const QLayer& L, const int8_t* x, int B, Workspace& ws,
                       int8_t* tmp, int8_t* out, cudaStream_t s) {
    const int H = L.h, W = L.wdt, M = B * H * W;
    if (cfg == Cfg::Fused || cfg == Cfg::FusedGemv) {
        if (L.cin == 1)
            conv3x3_pool_fused<28, 28, 4, 16><<<B, 256, 0, s>>>(x, L, out);
        else
            conv3x3_pool_fused<14, 14, 16, 32><<<B, 256, 0, s>>>(x, L, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cfg == Cfg::Naive) {
        conv3x3_naive<<<ceil_div(M * L.N, 256), 256, 0, s>>>(x, L, B, tmp);
    } else {
        im2col3x3<<<ceil_div(M * L.Kp, 256), 256, 0, s>>>(x, B, H, W, L.cin, L.Kp, ws.col);
        if (cfg == Cfg::Dp4aUnfused) {
            gemm<Epi::Raw>(Gemm::V4_Dp4a, ws.col, L.w_pad, nullptr, L.Kp, L, M, nullptr, ws.raw, s);
            bias_requant_kernel<<<ceil_div(M * L.N, 256), 256, 0, s>>>(ws.raw, L, M, tmp);
        } else {
            gemm<Epi::Requant>(gemm_for(cfg), ws.col, L.w_pad, L.wt, L.Kp, L, M, tmp, nullptr, s);
        }
    }
    maxpool2x2<<<ceil_div(B * (H / 2) * (W / 2) * L.N, 256), 256, 0, s>>>(tmp, B, H, W, L.N, out);
    CUDA_CHECK(cudaGetLastError());
}

// Full network on ws.in (already preprocessed). Leaves ws.logits and ws.pred.
inline void forward(const Model& net, Cfg cfg, int B, Workspace& ws, cudaStream_t s) {
    const auto& Ls = net.layers;
    if (!net.cnn) {
        fc_layer(cfg, Ls[0], ws.in, B, false, ws, ws.a, s);
        fc_layer(cfg, Ls[1], ws.a, B, false, ws, ws.b, s);
        fc_layer(cfg, Ls[2], ws.b, B, true, ws, nullptr, s);
    } else {
        conv_layer(cfg, Ls[0], ws.in, B, ws, ws.a, ws.b, s);   // -> b [B][14][14][16]
        conv_layer(cfg, Ls[1], ws.b, B, ws, ws.a, ws.c, s);    // -> c [B][7][7][32] = [B][1568]
        fc_layer(cfg, Ls[2], ws.c, B, false, ws, ws.a, s);
        fc_layer(cfg, Ls[3], ws.a, B, true, ws, nullptr, s);
    }
    argmax10<<<ceil_div(B, 256), 256, 0, s>>>(ws.logits, B, ws.pred);
    CUDA_CHECK(cudaGetLastError());
}
