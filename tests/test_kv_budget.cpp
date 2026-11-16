#include "../src/kev_backend_kv_budget.h"

#include <cstdlib>
#include <iostream>
#include <limits>

struct llama_context {
    uint32_t n_ctx;
    uint32_t n_ctx_seq;
};

void llama_free(llama_context * ctx) { delete ctx; }
uint32_t llama_n_ctx(const llama_context * ctx) { return ctx->n_ctx; }
uint32_t llama_n_ctx_seq(const llama_context * ctx) { return ctx->n_ctx_seq; }
llama_memory_breakdown llama_get_memory_breakdown(const llama_context * ctx) {
    llama_memory_breakdown_data data;
    data.context = ctx->n_ctx;
    return {{nullptr, data}};
}

static void check(bool ok, const char * message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}

int main() {
    llama_context * ctx = nullptr;
    llama_context_params params{};
    std::string error;
    unsigned calls = 0;
    uint32_t last_request = 0;
    auto create = [&](llama_context_params & p) {
        ++calls;
        last_request = p.n_ctx;
        const uint32_t seqs = p.n_seq_max ? p.n_seq_max : 1;
        const uint32_t padded = (p.n_ctx + 255) & ~uint32_t(255);
        const uint32_t per_seq = p.kv_unified ? padded : ((padded / seqs + 255) & ~uint32_t(255));
        ctx = new llama_context{per_seq * (p.kv_unified ? 1 : seqs), per_seq};
    };
    auto run = [&](uint32_t requested, uint32_t seqs, bool unified, uint64_t limit) {
        params = {};
        params.n_ctx = requested;
        params.n_seq_max = seqs;
        params.kv_unified = unified;
        error.clear();
        calls = 0;
        return kev_backend_kv_budget::init(ctx, params, limit, create, error);
    };
    auto release = [&]() { llama_free(ctx); ctx = nullptr; };

    check(run(8192, 5, false, 0) && ctx->n_ctx == 8960, "unbudgeted reference");
    release();
    check(run(8192, 5, false, 8960) && ctx->n_ctx == 8960 && last_request == 8192,
          "sufficient budget preserves unbudgeted capacity and request");
    release();
    check(run(8192, 5, false, 7680) && ctx->n_ctx == 7680, "budget shrinks aligned capacity");
    release();
    check(!run(8192, 5, false, 1279) && !ctx && error.find("minimum context exceeds") != std::string::npos,
          "budget below minimum fails");
    check(run(100, 8, false, 2048) && ctx->n_ctx == 2048, "small requested context aligns upward");
    release();
    check(run(257, 8, true, 512) && ctx->n_ctx == 512 && ctx->n_ctx_seq == 512, "unified alignment");
    release();
    check(run(257, 0, false, 512) && ctx->n_ctx == 512, "llama defaults zero sequences to one");
    release();
    check(!run(std::numeric_limits<uint32_t>::max(), 1, true, 1) && calls == 0,
          "total padding overflow rejected before create");
    check(!run(0xffffff00u, 2, false, 1) && calls == 0,
          "aligned total overflow rejected before create");
    std::cout << "KV budget tests passed\n";
}
