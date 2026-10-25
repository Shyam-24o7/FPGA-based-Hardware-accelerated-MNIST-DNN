// GPU side of the FPGA-vs-GPU study.
//
//   1. correctness  every configuration vs model/golden.py logits (bit-exact)
//   2. ladder       per-layer time of each optimisation step at batch 4096
//   3. sweep        end-to-end latency/throughput vs batch size, plain launches
//                   and CUDA Graphs
//   4. energy       NVML board power -> joules per inference (if supported)
//
// Usage: bench [--data ../data] [--out ../../results/gpu] [--quick] [--profile]
//   --profile runs each kernel variant exactly once at batch 4096 and exits,
//             for Nsight Compute (see gpu/profile_ncu.py)
// Writes correctness.csv, ladder.csv, sweep.csv, energy.csv into --out.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "network.cuh"

#ifdef USE_NVML
#include <nvml.h>
#endif

static std::string g_data = "../data";
static std::string g_out = ".";

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
template <class T>
static std::vector<T> read_bin(const std::string& file, size_t count) {
    std::string path = g_data + "/" + file;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s (run python model/export.py first)\n", path.c_str());
        exit(1);
    }
    std::vector<T> v(count);
    size_t got = fread(v.data(), sizeof(T), count, f);
    fclose(f);
    if (got != count) {
        fprintf(stderr, "%s: expected %zu elements, got %zu\n", path.c_str(), count, got);
        exit(1);
    }
    return v;
}

template <class T>
static T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static QLayer load_layer(const std::string& model, const std::string& name, int K, int N,
                         int cin = 0, int h = 0, int w = 0) {
    const std::string p = model + "_" + name + "_";
    auto wv = read_bin<int8_t>(p + "w.bin", (size_t)N * K);
    QLayer L;
    L.K = K;
    L.N = N;
    L.cin = cin;
    L.h = h;
    L.wdt = w;
    L.w = upload(wv);
    L.bias = upload(read_bin<int32_t>(p + "b.bin", N));
    L.m = upload(read_bin<int32_t>(p + "m.bin", N));
    L.sh = upload(read_bin<int32_t>(p + "sh.bin", N));
    // GEMM operand: [N][Kp] (K padded to 16 for conv), and its [Kp][N] transpose
    const int Kp = cin ? (K + 15) / 16 * 16 : K;
    std::vector<int8_t> pad((size_t)N * Kp, 0), tr((size_t)Kp * N, 0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            pad[(size_t)n * Kp + k] = wv[(size_t)n * K + k];
            tr[(size_t)k * N + n] = wv[(size_t)n * K + k];
        }
    L.Kp = Kp;
    L.w_pad = cin ? upload(pad) : L.w;
    L.wt = upload(tr);
    return L;
}

static Model load_dnn() {
    Model m;
    m.name = "dnn";
    m.layers = {load_layer("dnn", "fc1", 784, 256), load_layer("dnn", "fc2", 256, 128),
                load_layer("dnn", "fc3", 128, 10)};
    return m;
}

static Model load_cnn() {
    Model m;
    m.name = "cnn";
    m.cnn = true;
    m.layers = {load_layer("cnn", "conv1", 9 * 1, 16, 1, 28, 28), load_layer("cnn", "conv2", 9 * 16, 32, 16, 14, 14),
                load_layer("cnn", "fc1", 1568, 64), load_layer("cnn", "fc2", 64, 10)};
    return m;
}

// ---------------------------------------------------------------------------
// Timing: median-free but robust average over enough iterations for ~200 ms
// ---------------------------------------------------------------------------
template <class F>
static double time_ms(F&& f, cudaStream_t s) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i) f();                       // warm-up
    CUDA_CHECK(cudaEventRecord(e0, s));
    f();
    CUDA_CHECK(cudaEventRecord(e1, s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float one = 0;
    CUDA_CHECK(cudaEventElapsedTime(&one, e0, e1));
    const int iters = std::max(5, std::min(2000, (int)(200.0f / std::max(one, 1e-3f))));
    CUDA_CHECK(cudaEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) f();
    CUDA_CHECK(cudaEventRecord(e1, s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float total = 0;
    CUDA_CHECK(cudaEventElapsedTime(&total, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return total / iters;
}

struct Graph {
    cudaGraphExec_t exec = nullptr;
    void capture(const Model& net, Cfg cfg, int B, Workspace& ws, cudaStream_t s) {
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        forward(net, cfg, B, ws, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &g));
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, g, 0));   // same call on CUDA 11.4+ and 12
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    void launch(cudaStream_t s) { CUDA_CHECK(cudaGraphLaunch(exec, s)); }
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); }
};

static void load_input(const std::vector<uint8_t>& images, int first, int B, uint8_t* d_px,
                       Workspace& ws, cudaStream_t s) {
    CUDA_CHECK(cudaMemcpyAsync(d_px, images.data() + (size_t)first * 784, (size_t)B * 784,
                               cudaMemcpyHostToDevice, s));
    preprocess<<<ceil_div(B * 784, 256), 256, 0, s>>>(d_px, B * 784, ws.in);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Power sampling (NVML)
// ---------------------------------------------------------------------------
struct PowerSampler {
    bool ok = false;
#ifdef USE_NVML
    nvmlDevice_t dev{};
    std::atomic<bool> running{false};
    std::thread th;
    std::vector<double> watts;
    PowerSampler() {
        unsigned int mw = 0;
        ok = nvmlInit_v2() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex_v2(0, &dev) == NVML_SUCCESS &&
             nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS;
    }
    void start() {
        watts.clear();
        running = true;
        th = std::thread([this] {
            while (running) {
                unsigned int mw = 0;
                if (nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) watts.push_back(mw / 1000.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }
    double stop() {
        running = false;
        th.join();
        double sum = 0;
        for (double w : watts) sum += w;
        return watts.empty() ? 0.0 : sum / watts.size();
    }
#else
    void start() {}
    double stop() { return 0.0; }
#endif
};

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    bool quick = false, profile = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) g_data = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) g_out = argv[++i];
        else if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--profile")) profile = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  (sm_%d%d, %d SMs, %.1f GB)\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

    const int NTEST = 10000;
    auto images = read_bin<uint8_t>("mnist_test_images.bin", (size_t)NTEST * 784);
    auto labels = read_bin<uint8_t>("mnist_test_labels.bin", NTEST);
    Model nets[2] = {load_dnn(), load_cnn()};

    const int MAXB = 8192;
    Workspace ws;
    ws.alloc(MAXB);
    uint8_t* d_px = nullptr;
    CUDA_CHECK(cudaMalloc(&d_px, (size_t)MAXB * 784));
    uint8_t* h_px = nullptr;                                   // pinned, for the H2D-inclusive latency
    CUDA_CHECK(cudaMallocHost(&h_px, (size_t)MAXB * 784));
    memcpy(h_px, images.data(), (size_t)MAXB * 784 > images.size() ? images.size() : (size_t)MAXB * 784);
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));

    if (profile) {
        const int B = 4096;
        load_input(images, 0, B, d_px, ws, s);
        const QLayer& L = nets[0].layers[0];
        for (Gemm g : {Gemm::V0_Naive, Gemm::V1_Coalesced, Gemm::V2_SmemTiled, Gemm::V3_RegBlocked,
                       Gemm::V4_Dp4a, Gemm::WarpGemv})
            gemm<Epi::Requant>(g, ws.in, L.w, L.wt, L.K, L, B, ws.a, nullptr, s);
        for (Cfg cfg : {Cfg::Naive, Cfg::Dp4a, Cfg::Dp4aUnfused, Cfg::Fused})
            forward(nets[1], cfg, B, ws, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        printf("profile pass done\n");
        return 0;
    }

    // ---------------------------------------------------------------- 1.
    printf("\n== 1. Correctness vs golden.py (10000 test images) ==\n");
    FILE* fc = fopen((g_out + "/correctness.csv").c_str(), "w");
    if (!fc) { fprintf(stderr, "cannot write to %s\n", g_out.c_str()); return 1; }
    fprintf(fc, "model,config,logit_mismatch_images,accuracy\n");
    for (auto& net : nets) {
        auto gold = read_bin<int32_t>(net.name + "_golden_logits.bin", (size_t)NTEST * 10);
        for (Cfg cfg : kAllCfgs) {
            std::vector<int32_t> logits((size_t)NTEST * 10), pred(NTEST);
            for (int first = 0; first < NTEST; first += 1000) {
                load_input(images, first, 1000, d_px, ws, s);
                forward(net, cfg, 1000, ws, s);
                CUDA_CHECK(cudaMemcpyAsync(logits.data() + (size_t)first * 10, ws.logits, 1000 * 10 * 4,
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaMemcpyAsync(pred.data() + first, ws.pred, 1000 * 4, cudaMemcpyDeviceToHost, s));
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
            int bad = 0, correct = 0;
            for (int i = 0; i < NTEST; ++i) {
                bad += memcmp(&logits[(size_t)i * 10], &gold[(size_t)i * 10], 40) != 0;
                correct += pred[i] == labels[i];
            }
            printf("  %-4s %-18s mismatching images: %5d   accuracy %.2f%%%s\n", net.name.c_str(), cfg_name(cfg),
                   bad, 100.0 * correct / NTEST, bad ? "   <-- NOT bit-exact" : "");
            fprintf(fc, "%s,%s,%d,%.4f\n", net.name.c_str(), cfg_name(cfg), bad, (double)correct / NTEST);
        }
    }
    fclose(fc);

    // ---------------------------------------------------------------- 2.
    const int LB = quick ? 1024 : 4096;
    printf("\n== 2. Optimisation ladder, batch %d ==\n", LB);
    FILE* fl = fopen((g_out + "/ladder.csv").c_str(), "w");
    fprintf(fl, "model,layer,variant,ms,gops,speedup_vs_first\n");
    load_input(images, 0, std::min(LB, NTEST), d_px, ws, s);
    {
        // DNN fc1 GEMM: M=LB, K=784, N=256
        const QLayer& L = nets[0].layers[0];
        const double ops = 2.0 * LB * L.K * L.N;
        double base = 0;
        const Gemm order[] = {Gemm::V0_Naive, Gemm::V1_Coalesced, Gemm::V2_SmemTiled, Gemm::V3_RegBlocked,
                              Gemm::V4_Dp4a, Gemm::WarpGemv};
        for (Gemm g : order) {
            double ms = time_ms([&] { gemm<Epi::Requant>(g, ws.in, L.w, L.wt, L.K, L, LB, ws.a, nullptr, s); }, s);
            if (base == 0) base = ms;
            printf("  dnn fc1  %-22s %8.3f ms  %8.1f GOP/s  x%.1f\n", gemm_name(g), ms, ops / ms / 1e6, base / ms);
            fprintf(fl, "dnn,fc1,%s,%.5f,%.2f,%.3f\n", gemm_name(g), ms, ops / ms / 1e6, base / ms);
        }
        double ms = time_ms([&] {
            gemm<Epi::Raw>(Gemm::V4_Dp4a, ws.in, L.w, nullptr, L.K, L, LB, nullptr, ws.raw, s);
            bias_requant_kernel<<<ceil_div(LB * L.N, 256), 256, 0, s>>>(ws.raw, L, LB, ws.a);
        }, s);
        printf("  dnn fc1  %-22s %8.3f ms  %8.1f GOP/s  x%.1f\n", "v4_unfused_epilogue", ms, ops / ms / 1e6, base / ms);
        fprintf(fl, "dnn,fc1,v4_unfused_epilogue,%.5f,%.2f,%.3f\n", ms, ops / ms / 1e6, base / ms);
    }
    {
        // CNN conv layers (conv + ReLU + pool), each config's own conv path
        forward(nets[1], Cfg::Fused, LB, ws, s);             // realistic conv2 input in ws.b
        for (int li = 0; li < 2; ++li) {
            const QLayer& L = nets[1].layers[li];
            const double ops = 2.0 * LB * L.h * L.wdt * L.K * L.N;
            const int8_t* x = li == 0 ? ws.in : ws.b;
            int8_t* out = li == 0 ? ws.b : ws.c;
            double base = 0;
            const Cfg order[] = {Cfg::Naive, Cfg::Coalesced, Cfg::SmemTiled, Cfg::RegBlocked, Cfg::Dp4a,
                                 Cfg::Dp4aUnfused, Cfg::Fused};
            for (Cfg cfg : order) {
                double ms = time_ms([&] { conv_layer(cfg, L, x, LB, ws, ws.a, out, s); }, s);
                if (base == 0) base = ms;
                const char* lname = li == 0 ? "conv1" : "conv2";
                printf("  cnn %s %-22s %8.3f ms  %8.1f GOP/s  x%.1f\n", lname, cfg_name(cfg), ms, ops / ms / 1e6,
                       base / ms);
                fprintf(fl, "cnn,%s,%s,%.5f,%.2f,%.3f\n", lname, cfg_name(cfg), ms, ops / ms / 1e6, base / ms);
            }
        }
    }
    fclose(fl);

    // ---------------------------------------------------------------- 3.
    printf("\n== 3. End-to-end sweep (input resident on GPU) ==\n");
    FILE* fs = fopen((g_out + "/sweep.csv").c_str(), "w");
    fprintf(fs, "model,config,mode,batch,ms_per_batch,us_per_image,images_per_s\n");
    std::vector<int> batches = {1, 8, 64, 512, 4096};
    if (!quick) batches.push_back(8192);
    load_input(images, 0, std::min(MAXB, NTEST), d_px, ws, s);
    for (auto& net : nets) {
        for (Cfg cfg : kAllCfgs) {
            for (int B : batches) {
                if (cfg == Cfg::Naive && B > 512 && quick) continue;
                double ms = time_ms([&] { forward(net, cfg, B, ws, s); }, s);
                fprintf(fs, "%s,%s,stream,%d,%.5f,%.4f,%.1f\n", net.name.c_str(), cfg_name(cfg), B, ms,
                        ms * 1000 / B, B / ms * 1000);
                if (B == 1 || B == 4096)
                    printf("  %-4s %-18s B=%-5d %9.4f ms/batch  %10.0f img/s\n", net.name.c_str(), cfg_name(cfg), B,
                           ms, B / ms * 1000);
            }
        }
        // CUDA Graphs remove per-kernel launch overhead; matters most at batch 1
        for (Cfg cfg : {Cfg::Dp4a, Cfg::Fused, Cfg::FusedGemv}) {
            for (int B : {1, 8, 64}) {
                Graph g;
                g.capture(net, cfg, B, ws, s);
                double ms = time_ms([&] { g.launch(s); }, s);
                fprintf(fs, "%s,%s,graph,%d,%.5f,%.4f,%.1f\n", net.name.c_str(), cfg_name(cfg), B, ms,
                        ms * 1000 / B, B / ms * 1000);
                if (B == 1)
                    printf("  %-4s %-18s B=1 CUDA Graph %9.4f ms  (%.1f us)\n", net.name.c_str(), cfg_name(cfg), ms,
                           ms * 1000);
            }
        }
        // Batch-1 latency including the host->device copy of the image and the result back
        {
            Graph g;
            g.capture(net, Cfg::FusedGemv, 1, ws, s);
            int32_t h_pred = 0;
            double ms = time_ms([&] {
                CUDA_CHECK(cudaMemcpyAsync(d_px, h_px, 784, cudaMemcpyHostToDevice, s));
                preprocess<<<4, 256, 0, s>>>(d_px, 784, ws.in);
                g.launch(s);
                CUDA_CHECK(cudaMemcpyAsync(&h_pred, ws.pred, 4, cudaMemcpyDeviceToHost, s));
            }, s);
            fprintf(fs, "%s,fused_warp_gemv,graph_with_h2d,1,%.5f,%.4f,%.1f\n", net.name.c_str(), ms, ms * 1000,
                    1000 / ms);
            printf("  %-4s batch-1 incl. H2D/D2H copies     %9.4f ms  (%.1f us)\n", net.name.c_str(), ms, ms * 1000);
        }
    }
    fclose(fs);

    // ---------------------------------------------------------------- 4.
    printf("\n== 4. Energy (NVML board power) ==\n");
    FILE* fe = fopen((g_out + "/energy.csv").c_str(), "w");
    fprintf(fe, "model,config,batch,avg_watts,images_per_s,joules_per_image\n");
    PowerSampler ps;
    if (!ps.ok) {
        printf("  NVML power readings unavailable on this GPU/driver; measure with nvidia-smi instead\n"
               "  (see README section 'Energy measurement').\n");
    } else {
        for (auto& net : nets) {
            for (int B : {1, 4096}) {
                Cfg cfg = B == 1 ? Cfg::FusedGemv : Cfg::Fused;
                Graph g;
                g.capture(net, cfg, B, ws, s);
                for (int i = 0; i < 50; ++i) g.launch(s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                ps.start();
                auto t0 = std::chrono::steady_clock::now();
                long long n = 0;
                while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) {
                    for (int i = 0; i < 20; ++i) g.launch(s);
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    n += 20LL * B;
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double w = ps.stop();
                double ips = n / sec;
                printf("  %-4s %-16s B=%-5d %6.1f W  %10.0f img/s  %8.3f uJ/image\n", net.name.c_str(), cfg_name(cfg),
                       B, w, ips, w / ips * 1e6);
                fprintf(fe, "%s,%s,%d,%.2f,%.1f,%.9f\n", net.name.c_str(), cfg_name(cfg), B, w, ips, w / ips);
            }
        }
    }
    fclose(fe);

    printf("\nCSV results written to %s\n", g_out.c_str());
    ws.free_all();
    cudaFree(d_px);
    cudaFreeHost(h_px);
    return 0;
}
