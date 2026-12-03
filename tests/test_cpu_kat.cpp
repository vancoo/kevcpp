#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static bool close_enough(double expected, double actual) {
    if (!std::isfinite(expected) || !std::isfinite(actual)) return false;
    const double delta = std::fabs(expected - actual);
    return delta <= 1e-3 || delta <= 1e-3 * std::max(std::fabs(expected), std::fabs(actual));
}

static bool run_case(ggml_backend_t backend, int n, int threads) {
    // K=256 is required by the tiled Q8 kernel. N=128 exercises the tiled
    // path; N=1 exercises the small-batch vector dot path.
    constexpr int k = 256, m = 128;
    std::vector<float> a(m * k), b(n * k);
    uint32_t seed = 0x12345678u;
    auto next = [&seed]() {
        seed = seed * 1103515245u + 12345u;
        return float(int((seed >> 16) & 0x7fff) - 16384) / 16384.0f;
    };
    for (float & x : a) x = next();
    for (float & x : b) x = next();

    ggml_init_params params = {8u << 20, nullptr, true};
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    ggml_tensor * af = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * aq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
    ggml_tensor * bf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * cf = ggml_mul_mat(ctx, af, bf);
    ggml_tensor * cq = ggml_mul_mat(ctx, aq, bf);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, cf);
    ggml_build_forward_expand(graph, cq);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }

    const size_t qrow = ggml_row_size(GGML_TYPE_Q8_0, k);
    std::vector<uint8_t> qa(qrow * m), qb(qrow * n);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, a.data(), qa.data(), 0, m, k, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, b.data(), qb.data(), 0, n, k, nullptr);
    std::vector<float> da(m * k), db(n * k);
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (int i = 0; i < m; ++i) traits->to_float(qa.data() + i * qrow, da.data() + i * k, k);
    for (int i = 0; i < n; ++i) traits->to_float(qb.data() + i * qrow, db.data() + i * k, k);

    ggml_backend_tensor_set(af, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_set(aq, qa.data(), 0, qa.size());
    ggml_backend_tensor_set(bf, b.data(), 0, b.size() * sizeof(float));
    ggml_backend_cpu_set_n_threads(backend, threads);
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    std::vector<float> rf(m * n), rq(m * n);
    if (ok) {
        ggml_backend_tensor_get(cf, rf.data(), 0, rf.size() * sizeof(float));
        ggml_backend_tensor_get(cq, rq.data(), 0, rq.size() * sizeof(float));
        for (int j = 0; j < n && ok; ++j) {
            for (int i = 0; i < m; ++i) {
                double ef = 0, eq = 0;
                for (int x = 0; x < k; ++x) {
                    ef += double(a[i * k + x]) * b[j * k + x];
                    eq += double(da[i * k + x]) * db[j * k + x];
                }
                const size_t index = size_t(j) * m + i;
                if (!close_enough(ef, rf[index]) || !close_enough(eq, rq[index])) {
                    std::fprintf(stderr, "CPU KAT mismatch n=%d threads=%d row=%d col=%d F32 %.9g/%.9g Q8 %.9g/%.9g\n",
                                 n, threads, i, j, ef, double(rf[index]), eq, double(rq[index]));
                    ok = false;
                    break;
                }
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static int cpu_kat() {
    if (!close_enough(0.0, 0.0009) || !close_enough(100.0, 100.09) ||
        close_enough(0.0, 0.002) || close_enough(10.0, 27.0) ||
        close_enough(1.0, NAN) || close_enough(INFINITY, INFINITY)) {
        std::fprintf(stderr, "CPU KAT comparison self-check failed\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { std::fprintf(stderr, "CPU backend initialization failed\n"); return 1; }
    bool ok = true;
    for (int threads : {1, 4}) {
        for (int n : {1, 128}) {
            const bool passed = run_case(backend, n, threads);
            std::printf("CPU KAT n=%d threads=%d: %s\n", n, threads, passed ? "PASS" : "FAIL");
            ok = passed && ok;
        }
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

#ifdef KEV_CPU_KAT_EXPORT
#if defined(_WIN32)
extern "C" __declspec(dllexport) int kev_cpu_variant_kat() { return cpu_kat(); }
#else
extern "C" __attribute__((visibility("default"))) int kev_cpu_variant_kat() { return cpu_kat(); }
#endif
#else
int main() { return cpu_kat(); }
#endif
