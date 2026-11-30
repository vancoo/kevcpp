#include "../src/kev_backend_kv_budget.h"

#include <cstdio>
#include <limits>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_kv_budget_integration model.gguf\n");
        return 2;
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) return 1;

    auto params = llama_context_default_params();
    params.n_ctx = 1024;
    params.n_seq_max = 5;
    params.kv_unified = false;
    params.n_batch = 2048;
    params.n_ubatch = 64;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    llama_context * ctx = nullptr;
    std::string error;
    auto create = [&](llama_context_params & p) { ctx = llama_init_from_model(model, p); };
    if (!kev_backend_kv_budget::init(ctx, params, 0, create, error)) {
        std::fprintf(stderr, "unbudgeted init: %s\n", error.c_str());
        llama_model_free(model);
        return 1;
    }
    const uint32_t baseline_ctx = llama_n_ctx(ctx);
    const uint32_t baseline_seq = llama_n_ctx_seq(ctx);
    const uint32_t baseline_batch = llama_n_batch(ctx);
#ifdef KEV_BITNET_CPU
    uint64_t memory_bytes = 0, model_bytes = 0, compute_bytes = 0;
    for (const auto & item : llama_get_memory_breakdown(ctx)) {
        memory_bytes += item.second.context;
        model_bytes += item.second.model;
        compute_bytes += item.second.compute;
    }
    if (!memory_bytes || !model_bytes || !compute_bytes) {
        std::fprintf(stderr, "expected distinct context, model, and compute buffers\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
#endif
    llama_free(ctx);
    ctx = nullptr;
    const bool ok = kev_backend_kv_budget::init(ctx, params,
#ifdef KEV_BITNET_CPU
        memory_bytes,
#else
        std::numeric_limits<uint64_t>::max(),
#endif
        create, error);
    const bool same = ok && llama_n_ctx(ctx) == baseline_ctx && llama_n_ctx_seq(ctx) == baseline_seq &&
                      llama_n_batch(ctx) == baseline_batch && baseline_ctx == 1280 && baseline_batch == 1024;
    std::fprintf(stderr, "unbudgeted vs budgeted: n_ctx=%u/%u, n_ctx_seq=%u/%u, n_batch=%u/%u%s%s\n",
                 baseline_ctx, ok ? llama_n_ctx(ctx) : 0, baseline_seq, ok ? llama_n_ctx_seq(ctx) : 0,
                  baseline_batch, ok ? llama_n_batch(ctx) : 0, error.empty() ? "" : ", error=", error.c_str());
#ifdef KEV_BITNET_CPU
    std::fprintf(stderr, "budgeted context=%llu, excluded model=%llu, excluded compute=%llu bytes\n",
        (unsigned long long)memory_bytes, (unsigned long long)model_bytes, (unsigned long long)compute_bytes);
#endif
    if (ctx) llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return same ? 0 : 1;
}
