// CPU baselines for the FPGA-vs-GPU study, bit-exact with model/golden.py.
//
//   naive      single thread, direct loops (the textbook implementation)
//   optimized  im2col for convolutions, SIMD INT8 dot products
//              (AVX2 _mm256_maddubs_epi16 on x86, NEON vmull/vpadal on ARM),
//              4 output rows per pass to reuse each activation load, and a
//              persistent thread pool (no thread creation per layer)
//
// The same source builds on the RTX 4060 laptop (x86) and natively on the
// KV260's Cortex-A53 (ARM), so "speed-up over CPU" can be quoted on both.
//
// Usage: cpu_infer [--data ../../gpu/data] [--out ../../results/cpu] [--threads N] [--quick]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define SIMD_NAME "AVX2"
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define SIMD_NAME "NEON"
#else
#define SIMD_NAME "scalar"
#endif

static std::string g_data = "../../gpu/data";
static std::string g_out = "../../results/cpu";

// ---------------------------------------------------------------------------
// Data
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

struct Layer {
    std::vector<int8_t> w;           // fc [N][K], conv [Cout][3][3][Cin]
    std::vector<int32_t> b, m, sh;
    int K = 0, N = 0, cin = 0, h = 0, wd = 0;
};

static Layer load_layer(const std::string& model, const std::string& name, int K, int N,
                        int cin = 0, int h = 0, int wd = 0) {
    const std::string p = model + "_" + name + "_";
    Layer L;
    L.K = K; L.N = N; L.cin = cin; L.h = h; L.wd = wd;
    L.w = read_bin<int8_t>(p + "w.bin", (size_t)N * K);
    L.b = read_bin<int32_t>(p + "b.bin", N);
    L.m = read_bin<int32_t>(p + "m.bin", N);
    L.sh = read_bin<int32_t>(p + "sh.bin", N);
    return L;
}

struct Model {
    std::string name;
    bool cnn = false;
    std::vector<Layer> layers;
};

static inline int8_t requant(int32_t acc, int32_t m, int32_t sh) {
    int64_t y = ((int64_t)acc * m + ((int64_t)1 << (sh - 1))) >> sh;
    return (int8_t)std::min<int64_t>(std::max<int64_t>(y, 0), 127);
}

// ---------------------------------------------------------------------------
// Naive implementation
// ---------------------------------------------------------------------------
static void fc_naive(const int8_t* x, const Layer& L, int B, bool last, int8_t* yq, int32_t* yl) {
    for (int b = 0; b < B; ++b)
        for (int n = 0; n < L.N; ++n) {
            int32_t acc = L.b[n];
            for (int k = 0; k < L.K; ++k) acc += (int32_t)x[(size_t)b * L.K + k] * L.w[(size_t)n * L.K + k];
            if (last) yl[(size_t)b * L.N + n] = acc;
            else      yq[(size_t)b * L.N + n] = requant(acc, L.m[n], L.sh[n]);
        }
}

static void conv_naive(const int8_t* x, const Layer& L, int B, int8_t* y) {
    const int H = L.h, W = L.wd, C = L.cin;
    for (int b = 0; b < B; ++b)
        for (int oy = 0; oy < H; ++oy)
            for (int ox = 0; ox < W; ++ox)
                for (int co = 0; co < L.N; ++co) {
                    int32_t acc = L.b[co];
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            int iy = oy + ky - 1, ix = ox + kx - 1;
                            if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                            for (int ci = 0; ci < C; ++ci)
                                acc += (int32_t)x[(((size_t)b * H + iy) * W + ix) * C + ci] *
                                       L.w[(((size_t)co * 3 + ky) * 3 + kx) * C + ci];
                        }
                    y[(((size_t)b * H + oy) * W + ox) * L.N + co] = requant(acc, L.m[co], L.sh[co]);
                }
}

static void pool_naive(const int8_t* x, int B, int H, int W, int C, int8_t* y) {
    for (int b = 0; b < B; ++b)
        for (int py = 0; py < H / 2; ++py)
            for (int px = 0; px < W / 2; ++px)
                for (int c = 0; c < C; ++c) {
                    auto at = [&](int yy, int xx) { return x[(((size_t)b * H + yy) * W + xx) * C + c]; };
                    int8_t v = std::max(std::max(at(2 * py, 2 * px), at(2 * py, 2 * px + 1)),
                                        std::max(at(2 * py + 1, 2 * px), at(2 * py + 1, 2 * px + 1)));
                    y[(((size_t)b * (H / 2) + py) * (W / 2) + px) * C + c] = v;
                }
}

// ---------------------------------------------------------------------------
// SIMD INT8 dot products: activations are unsigned 7-bit, weights signed int8.
// dot4 computes 4 weight rows against one activation row, loading each
// activation vector once (register blocking).
// ---------------------------------------------------------------------------
static inline void dot4(const int8_t* a, const int8_t* w0, const int8_t* w1, const int8_t* w2,
                        const int8_t* w3, int K, int32_t out[4]) {
    int k = 0;
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if defined(__AVX2__)
    // maddubs: u8 x s8 -> pairwise int16 sums. |sum| <= 2*127*127 = 32258, no saturation.
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
    for (; k + 32 <= K; k += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + k));
        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_loadu_si256((const __m256i*)(w0 + k))), ones));
        c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_loadu_si256((const __m256i*)(w1 + k))), ones));
        c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_loadu_si256((const __m256i*)(w2 + k))), ones));
        c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_loadu_si256((const __m256i*)(w3 + k))), ones));
    }
    auto hsum = [](__m256i v) {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    };
    s0 = hsum(c0); s1 = hsum(c1); s2 = hsum(c2); s3 = hsum(c3);
#elif defined(__ARM_NEON)
    // vmull_s8 + vmlal_s8: two int8 products per int16 lane (<= 32258), vpadalq widens to int32.
    int32x4_t c0 = vdupq_n_s32(0), c1 = c0, c2 = c0, c3 = c0;
    for (; k + 16 <= K; k += 16) {
        int8x16_t va = vld1q_s8(a + k);
        int8x8_t lo = vget_low_s8(va), hi = vget_high_s8(va);
        int8x16_t v0 = vld1q_s8(w0 + k), v1 = vld1q_s8(w1 + k), v2 = vld1q_s8(w2 + k), v3 = vld1q_s8(w3 + k);
        c0 = vpadalq_s16(c0, vmlal_s8(vmull_s8(lo, vget_low_s8(v0)), hi, vget_high_s8(v0)));
        c1 = vpadalq_s16(c1, vmlal_s8(vmull_s8(lo, vget_low_s8(v1)), hi, vget_high_s8(v1)));
        c2 = vpadalq_s16(c2, vmlal_s8(vmull_s8(lo, vget_low_s8(v2)), hi, vget_high_s8(v2)));
        c3 = vpadalq_s16(c3, vmlal_s8(vmull_s8(lo, vget_low_s8(v3)), hi, vget_high_s8(v3)));
    }
    s0 = vaddvq_s32(c0); s1 = vaddvq_s32(c1); s2 = vaddvq_s32(c2); s3 = vaddvq_s32(c3);
#endif
    for (; k < K; ++k) {
        int32_t av = a[k];
        s0 += av * w0[k]; s1 += av * w1[k]; s2 += av * w2[k]; s3 += av * w3[k];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// ---------------------------------------------------------------------------
// Persistent thread pool: workers sleep between jobs, the caller participates,
// work is handed out in chunks through an atomic counter.
// ---------------------------------------------------------------------------
class Pool {
public:
    explicit Pool(int n) : n_(std::max(1, n)) {
        for (int i = 1; i < n_; ++i) th_.emplace_back([this] { worker(); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> g(mu_); stop_ = true; ++gen_; }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    void run(int64_t n, const std::function<void(int64_t, int64_t)>& f) {
        if (n_ == 1 || n == 1) { f(0, n); return; }
        {
            std::lock_guard<std::mutex> g(mu_);
            job_ = &f;
            total_ = n;
            chunk_ = std::max<int64_t>(1, n / (n_ * 4));
            next_ = 0;
            active_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return active_ == 0; });
    }

private:
    void work() {
        int64_t i;
        while ((i = next_.fetch_add(chunk_)) < total_) (*job_)(i, std::min(i + chunk_, total_));
    }
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            work();
            std::lock_guard<std::mutex> g(mu_);
            if (--active_ == 0) done_cv_.notify_one();
        }
    }
    int n_;
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    std::atomic<int64_t> next_{0};
    int64_t total_ = 0, chunk_ = 1;
    int active_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// ---------------------------------------------------------------------------
// Optimized implementation
// ---------------------------------------------------------------------------
// FC: work item = (image, block of 4 output neurons). N % 2 == 0 for every layer; a
// trailing block of 2 reuses dot4 with duplicated rows.
static void fc_opt(Pool& pool, const int8_t* x, const Layer& L, int B, bool last, int8_t* yq, int32_t* yl) {
    const int NB = (L.N + 3) / 4;
    pool.run((int64_t)B * NB, [&](int64_t lo, int64_t hi) {
        for (int64_t it = lo; it < hi; ++it) {
            const int b = (int)(it / NB), n0 = (int)(it % NB) * 4;
            const int8_t* xr = x + (size_t)b * L.K;
            const int8_t* wr[4];
            for (int j = 0; j < 4; ++j) wr[j] = L.w.data() + (size_t)std::min(n0 + j, L.N - 1) * L.K;
            int32_t acc[4];
            dot4(xr, wr[0], wr[1], wr[2], wr[3], L.K, acc);
            for (int j = 0; j < 4 && n0 + j < L.N; ++j) {
                const int n = n0 + j;
                if (last) yl[(size_t)b * L.N + n] = acc[j] + L.b[n];
                else      yq[(size_t)b * L.N + n] = requant(acc[j] + L.b[n], L.m[n], L.sh[n]);
            }
        }
    });
}

// conv: work item = one output row of one image. im2col that row into a
// thread-local [W][9*Cin] buffer, then dot4 over output channels with the
// requant epilogue fused. Pooling follows as a cheap separate pass.
static void conv_opt(Pool& pool, const int8_t* x, const Layer& L, int B, int8_t* y) {
    const int H = L.h, W = L.wd, C = L.cin, K = 9 * C;
    pool.run((int64_t)B * H, [&](int64_t lo, int64_t hi) {
        // One buffer per chunk of rows, not thread_local: MinGW-w64 crashes at
        // exit when destroying thread_local objects of the pool's threads.
        std::vector<int8_t> col((size_t)W * K);
        for (int64_t it = lo; it < hi; ++it) {
            const int b = (int)(it / H), oy = (int)(it % H);
            for (int ox = 0; ox < W; ++ox) {
                int8_t* cr = col.data() + (size_t)ox * K;
                for (int t = 0; t < 9; ++t) {
                    int iy = oy + t / 3 - 1, ix = ox + t % 3 - 1;
                    if (iy < 0 || iy >= H || ix < 0 || ix >= W) memset(cr + t * C, 0, C);
                    else memcpy(cr + t * C, x + (((size_t)b * H + iy) * W + ix) * C, C);
                }
            }
            for (int ox = 0; ox < W; ++ox) {
                const int8_t* cr = col.data() + (size_t)ox * K;
                int8_t* out = y + (((size_t)b * H + oy) * W + ox) * L.N;
                for (int co = 0; co < L.N; co += 4) {
                    int32_t acc[4];
                    dot4(cr, &L.w[(size_t)co * K], &L.w[(size_t)(co + 1) * K], &L.w[(size_t)(co + 2) * K],
                         &L.w[(size_t)(co + 3) * K], K, acc);
                    for (int j = 0; j < 4; ++j) out[co + j] = requant(acc[j] + L.b[co + j], L.m[co + j], L.sh[co + j]);
                }
            }
        }
    });
}

static void pool_opt(Pool& pool, const int8_t* x, int B, int H, int W, int C, int8_t* y) {
    pool.run((int64_t)B * (H / 2), [&](int64_t lo, int64_t hi) {
        for (int64_t it = lo; it < hi; ++it) {
            const int b = (int)(it / (H / 2)), py = (int)(it % (H / 2));
            const int8_t* r0 = x + ((size_t)b * H + 2 * py) * W * C;
            const int8_t* r1 = r0 + (size_t)W * C;
            int8_t* o = y + ((size_t)b * (H / 2) + py) * (W / 2) * C;
            for (int px = 0; px < W / 2; ++px)
                for (int c = 0; c < C; ++c) {
                    const size_t i0 = (size_t)(2 * px) * C + c, i1 = i0 + C;
                    o[(size_t)px * C + c] = std::max(std::max(r0[i0], r0[i1]), std::max(r1[i0], r1[i1]));
                }
        }
    });
}

// ---------------------------------------------------------------------------
struct Buffers {
    std::vector<int8_t> in, a, b, c;
    std::vector<int32_t> logits;
    void alloc(int B) {
        in.resize((size_t)B * 784);
        a.resize((size_t)B * 28 * 28 * 16);
        b.resize(a.size());
        c.resize(a.size());
        logits.resize((size_t)B * 10);
    }
};

static void preprocess(const uint8_t* px, int B, int8_t* x) {
    for (size_t i = 0; i < (size_t)B * 784; ++i) x[i] = (int8_t)(px[i] >> 1);
}

static void forward(const Model& net, bool opt, Pool& pool, int B, Buffers& bf) {
    const auto& Ls = net.layers;
    if (!net.cnn) {
        if (opt) {
            fc_opt(pool, bf.in.data(), Ls[0], B, false, bf.a.data(), nullptr);
            fc_opt(pool, bf.a.data(), Ls[1], B, false, bf.b.data(), nullptr);
            fc_opt(pool, bf.b.data(), Ls[2], B, true, nullptr, bf.logits.data());
        } else {
            fc_naive(bf.in.data(), Ls[0], B, false, bf.a.data(), nullptr);
            fc_naive(bf.a.data(), Ls[1], B, false, bf.b.data(), nullptr);
            fc_naive(bf.b.data(), Ls[2], B, true, nullptr, bf.logits.data());
        }
        return;
    }
    if (opt) {
        conv_opt(pool, bf.in.data(), Ls[0], B, bf.a.data());
        pool_opt(pool, bf.a.data(), B, 28, 28, 16, bf.b.data());
        conv_opt(pool, bf.b.data(), Ls[1], B, bf.a.data());
        pool_opt(pool, bf.a.data(), B, 14, 14, 32, bf.c.data());
        fc_opt(pool, bf.c.data(), Ls[2], B, false, bf.a.data(), nullptr);
        fc_opt(pool, bf.a.data(), Ls[3], B, true, nullptr, bf.logits.data());
    } else {
        conv_naive(bf.in.data(), Ls[0], B, bf.a.data());
        pool_naive(bf.a.data(), B, 28, 28, 16, bf.b.data());
        conv_naive(bf.b.data(), Ls[1], B, bf.a.data());
        pool_naive(bf.a.data(), B, 14, 14, 32, bf.c.data());
        fc_naive(bf.c.data(), Ls[2], B, false, bf.a.data(), nullptr);
        fc_naive(bf.a.data(), Ls[3], B, true, nullptr, bf.logits.data());
    }
}

static std::string cpu_name() {
#if defined(_WIN32)
    const char* p = getenv("PROCESSOR_IDENTIFIER");
    return p ? p : "unknown";
#else
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0 || line.rfind("Model", 0) == 0) {
            auto pos = line.find(':');
            return pos == std::string::npos ? line : line.substr(pos + 2);
        }
    return "unknown";
#endif
}

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    int threads = (int)std::thread::hardware_concurrency();
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) g_data = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) g_out = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quick")) quick = true;
    }
    threads = std::max(1, threads);
    const std::string cpu = cpu_name();
    printf("CPU: %s, SIMD: %s, threads: %d\n", cpu.c_str(), SIMD_NAME, threads);

    const int NTEST = 10000;
    auto images = read_bin<uint8_t>("mnist_test_images.bin", (size_t)NTEST * 784);
    auto labels = read_bin<uint8_t>("mnist_test_labels.bin", NTEST);
    Model nets[2];
    nets[0].name = "dnn";
    nets[0].layers = {load_layer("dnn", "fc1", 784, 256), load_layer("dnn", "fc2", 256, 128),
                      load_layer("dnn", "fc3", 128, 10)};
    nets[1].name = "cnn";
    nets[1].cnn = true;
    nets[1].layers = {load_layer("cnn", "conv1", 9, 16, 1, 28, 28), load_layer("cnn", "conv2", 144, 32, 16, 14, 14),
                      load_layer("cnn", "fc1", 1568, 64), load_layer("cnn", "fc2", 64, 10)};

    Pool pool1(1), poolN(threads);
    const int MAXB = 1024;
    Buffers bf;
    bf.alloc(MAXB);

    // ------------------------------------------------------------ correctness
    printf("\n== Correctness vs golden.py ==\n");
    FILE* fo = fopen((g_out + "/cpu_bench.csv").c_str(), "w");
    if (!fo) {
        fprintf(stderr, "cannot write %s/cpu_bench.csv (create the directory first)\n", g_out.c_str());
        return 1;
    }
    fprintf(fo, "cpu,simd,model,impl,threads,batch,ms_per_batch,us_per_image,images_per_s,mismatch_images,checked_images\n");
    int mism[2][2] = {}, checked[2][2] = {};
    for (int mi = 0; mi < 2; ++mi) {
        auto gold = read_bin<int32_t>(nets[mi].name + "_golden_logits.bin", (size_t)NTEST * 10);
        for (int opt = 0; opt < 2; ++opt) {
            const int n = opt ? NTEST : (quick ? 500 : 2000);   // naive is slow; a subset is enough
            int bad = 0, correct = 0;
            for (int first = 0; first < n; first += MAXB) {
                const int B = std::min(MAXB, n - first);
                preprocess(images.data() + (size_t)first * 784, B, bf.in.data());
                forward(nets[mi], opt, poolN, B, bf);
                for (int i = 0; i < B; ++i) {
                    const int32_t* l = &bf.logits[(size_t)i * 10];
                    bad += memcmp(l, &gold[(size_t)(first + i) * 10], 40) != 0;
                    correct += (int)(std::max_element(l, l + 10) - l) == labels[first + i];
                }
            }
            mism[mi][opt] = bad;
            checked[mi][opt] = n;
            printf("  %s %-9s %5d images, %d mismatching, accuracy %.2f%%%s\n", nets[mi].name.c_str(),
                   opt ? "optimized" : "naive", n, bad, 100.0 * correct / n, bad ? "  <-- NOT bit-exact" : "");
        }
    }

    // ------------------------------------------------------------ timing
    printf("\n== Latency (batch 1, median of single-image runs) and throughput ==\n");
    struct Run { int opt; Pool* p; };
    const Run runs[] = {{0, &pool1}, {1, &pool1}, {1, &poolN}};
    for (int mi = 0; mi < 2; ++mi) {
        for (const Run& r : runs) {
            if (r.p == &poolN && threads == 1) continue;
            // batch 1: median over many single-image inferences
            std::vector<double> t;
            const int reps = r.opt ? (quick ? 200 : 1000) : (quick ? 30 : 100);
            for (int i = 0; i < reps + 5; ++i) {
                preprocess(images.data() + (size_t)(i % NTEST) * 784, 1, bf.in.data());
                auto t0 = Clock::now();
                forward(nets[mi], r.opt, *r.p, 1, bf);
                double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                if (i >= 5) t.push_back(us);
            }
            std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
            const double lat = t[t.size() / 2];
            // throughput: one large batch, repeated
            const int B = r.opt ? MAXB : (quick ? 64 : 256);
            preprocess(images.data(), B, bf.in.data());
            forward(nets[mi], r.opt, *r.p, B, bf);
            int it = 0;
            auto t0 = Clock::now();
            double el = 0;
            do {
                forward(nets[mi], r.opt, *r.p, B, bf);
                ++it;
                el = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            } while (el < (quick ? 300 : 1500));
            const double ms = el / it;
            const char* impl = r.opt ? "optimized" : "naive";
            const int nt = r.p->size();
            printf("  %s %-9s %2d thr  latency %9.1f us   throughput %10.0f img/s (batch %d)\n",
                   nets[mi].name.c_str(), impl, nt, lat, B / ms * 1000, B);
            fprintf(fo, "\"%s\",%s,%s,%s,%d,1,%.6f,%.3f,%.1f,%d,%d\n", cpu.c_str(), SIMD_NAME, nets[mi].name.c_str(),
                    impl, nt, lat / 1000, lat, 1e6 / lat, mism[mi][r.opt], checked[mi][r.opt]);
            fprintf(fo, "\"%s\",%s,%s,%s,%d,%d,%.6f,%.3f,%.1f,%d,%d\n", cpu.c_str(), SIMD_NAME, nets[mi].name.c_str(),
                    impl, nt, B, ms, ms * 1000 / B, B / ms * 1000, mism[mi][r.opt], checked[mi][r.opt]);
        }
    }
    fclose(fo);
    printf("\nwrote %s/cpu_bench.csv\n", g_out.c_str());
    return (mism[0][0] | mism[0][1] | mism[1][0] | mism[1][1]) ? 2 : 0;
}
