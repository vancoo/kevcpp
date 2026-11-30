#include "../../src/kev_backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s (%s)\n", __LINE__, #x, err); return 1; } } while (0)
int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3) return 2;
    char err[1024] = {};
#ifdef _WIN32
    auto lib = LoadLibraryA(argv[1]);
    auto symbol = [&](const char * s) { return reinterpret_cast<void *>(GetProcAddress(lib, s)); };
#else
    auto lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    auto symbol = [&](const char * s) { return dlsym(lib, s); };
#endif
    CHECK(lib);
    auto meta_fn = reinterpret_cast<kev_backend_meta (*)()>(symbol("kev_backend_get_meta"));
    auto ops_fn = reinterpret_cast<kev_backend_ops (*)()>(symbol("kev_backend_get_ops"));
    auto chat = reinterpret_cast<kev_backend_chat_data_fn>(symbol("kev_backend_get_chat_data"));
    CHECK(meta_fn && ops_fn && chat && symbol("kev_backend_create") && symbol("kev_backend_destroy"));
    const auto meta = meta_fn(); const auto ops = ops_fn();
    CHECK(meta.abi_version == KEV_BACKEND_ABI_VERSION && meta.struct_size == sizeof(meta));
#ifdef KEV_SENSENOVA_CUDA
    CHECK(std::strcmp(meta.name, "sensenova-cuda") == 0 && std::strcmp(meta.device, "gpu") == 0);
#elif defined(KEV_SENSENOVA_CPU)
    CHECK(std::strcmp(meta.name, "sensenova-cpu") == 0 && std::strcmp(meta.device, "cpu") == 0);
#else
    CHECK(std::strcmp(meta.name, "sensenova-vulkan") == 0 && std::strcmp(meta.device, "gpu") == 0);
#endif
    CHECK(!(meta.capabilities & KEV_BACKEND_CAP_SEQ_MEMORY) && (meta.capabilities & KEV_BACKEND_CAP_HIDDEN_READ) && (meta.capabilities & KEV_BACKEND_CAP_LOGITS_READ));
    CHECK((meta.capabilities & KEV_BACKEND_CAP_KV_BUDGET) && !ops.decode_batch && !ops.decode_multi_seq && !ops.vocab_opaque);
    kev_backend_t * b = nullptr; CHECK(ops.create(&b) == 0 && b);
    size_t needed = 42;
    CHECK(chat(nullptr, KEV_BACKEND_CHAT_TEMPLATE, nullptr, 0, &needed, err, sizeof(err)) == 1 && needed == 0);
    needed = 42; CHECK(chat(b, KEV_BACKEND_CHAT_TEMPLATE, nullptr, 0, &needed, err, sizeof(err)) == 1 && needed == 0);
    CHECK(chat(b, KEV_BACKEND_CHAT_TEMPLATE, nullptr, 0, nullptr, err, sizeof(err)) == 1);
    kev_backend_params p{}; p.struct_size = sizeof(p); p.model_path = "unused"; p.lm_head = 1; p.n_gpu_layers = -1;
    p.kv_budget_auto = 1; CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "budget"));
    p.kv_budget_auto = 0; p.moe_offload = 1; CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "MoE"));
    p.moe_offload = 0; p.n_gpu_layers = 0;
#ifdef KEV_SENSENOVA_CPU
    CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "model load failed"));
    p.n_gpu_layers = -1; CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "n_gpu_layers"));
#else
    CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "n_gpu_layers"));
#endif
    if (argc == 2) { ops.destroy(b); return 0; }

    p.model_path = argv[2]; p.n_gpu_layers = -1; p.n_ctx = 256; p.n_seq_max = 4;
#ifdef KEV_SENSENOVA_CPU
    p.n_gpu_layers = 0;
#endif
    p.n_batch = 64; p.n_ubatch = 8; p.n_threads = 4; p.embeddings = 1;
    // The 256-token model uses 14 MiB attention KV plus 351.75 MiB recurrent
    // state on the tested model. Rejecting 32 MiB verifies both are counted.
    p.kv_budget_bytes = 32ULL * 1024 * 1024;
    CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "exceeds KV budget"));
    p.kv_budget_bytes = 512ULL * 1024 * 1024;
    CHECK(ops.init(b, &p, err, sizeof(err)) == 0);
    CHECK(ops.n_ctx_seq_capacity(b) == 256);
    CHECK(chat(b, -1, nullptr, 0, &needed, err, sizeof(err)) == 1 && needed == 0);
    CHECK(chat(b, KEV_BACKEND_CHAT_BOS, nullptr, 0, nullptr, err, sizeof(err)) == 1);
    for (int kind : {KEV_BACKEND_CHAT_TEMPLATE, KEV_BACKEND_CHAT_BOS, KEV_BACKEND_CHAT_EOS}) {
        needed = 0;
        CHECK(chat(b, kind, nullptr, 0, &needed, err, sizeof(err)) == 2 && needed > 0);
        std::vector<char> value(needed, 'x');
        CHECK(chat(b, kind, value.data(), needed - 1, &needed, err, sizeof(err)) == 2 && value[0] == 'x');
        CHECK(chat(b, kind, value.data(), value.size(), &needed, err, sizeof(err)) == 0);
        CHECK(needed == value.size() && std::strlen(value.data()) + 1 == needed);
        if (kind == KEV_BACKEND_CHAT_TEMPLATE) CHECK(std::strstr(value.data(), "messages"));
        if (kind == KEV_BACKEND_CHAT_EOS) CHECK(std::strcmp(value.data(), "<|im_end|>") == 0);
    }
    int32_t ids[64]; const int n = ops.tokenize(b, "The quick brown fox jumps over the lazy dog.", -1, true, false, ids, 64, err, sizeof(err)); CHECK(n >= 4);
    int32_t requested[] = {1, n - 1};
    kev_backend_decode_seq d{ids, n, 0, 0, requested, 2}; CHECK(ops.decode_seq(b, &d, err, sizeof(err)) == 0);
    float first, last, tmp; CHECK(!ops.read_logits(b, 1, ids[0], &first)); CHECK(!ops.read_logits(b, n - 1, ids[0], &last));
    CHECK(!ops.read_logits(b, -1, ids[0], &tmp) && tmp == last); CHECK(ops.read_logits(b, 0, ids[0], &tmp));
    std::vector<float> a(size_t(ops.model_n_embd(b))), z(a.size());
    CHECK(!ops.read_hidden(b, 1, a.data(), a.size() * sizeof(float), err, sizeof(err)));
    CHECK(!ops.read_hidden(b, -1, z.data(), z.size() * sizeof(float), err, sizeof(err)));
    CHECK(std::isfinite(first) && std::isfinite(last)); for (float v : a) CHECK(std::isfinite(v));
    CHECK(!ops.seq_clear(b, 0)); d.n_tokens = n - 1; d.n_logits_pos = 0; d.logits_pos = nullptr;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    d.seq = 1; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    CHECK(ops.seq_copy(b, 0, 1));
    int32_t output = 0; d.tokens = ids + n - 1; d.n_tokens = 1; d.start_pos = n - 1; d.logits_pos = &output; d.n_logits_pos = 1; d.seq = 1;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); CHECK(!ops.read_logits(b, 0, ids[0], &first));
    d.seq = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); CHECK(!ops.read_logits(b, 0, ids[0], &last));
    CHECK(std::fabs(first - last) <= 1e-3f + 1e-3f * std::fabs(last));
    CHECK(ops.decode_seq(b, &d, err, sizeof(err)));
    CHECK(!ops.seq_clear(b, 0)); CHECK(!ops.seq_copy(b, 0, 1));
    d.seq = 1; d.start_pos = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    CHECK(!ops.seq_clear(b, 1));
    ops.destroy(b);
    CHECK(!ops.create(&b) && b); p.kv_budget_bytes = 0;
#ifdef KEV_SENSENOVA_CPU
    p.n_gpu_layers = 0;
#endif
    CHECK(!ops.init(b, &p, err, sizeof(err)) && ops.n_ctx_seq_capacity(b) == 256);
    ops.destroy(b); return 0;
}
