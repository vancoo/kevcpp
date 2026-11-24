#include "../src/kev_backend.h"
#include <algorithm>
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

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s; error: %s\n", __LINE__, #x, err); return 1; } } while (0)
int main(int argc, char ** argv) {
    char err[1024] = {};
    if (argc != 4 || !*argv[2]) { std::fprintf(stderr, "usage: test_ik_plugin plugin model reference\n"); return 2; }
#ifdef _WIN32
    auto lib = LoadLibraryA(argv[1]);
    auto sym = [&](const char * s) { return reinterpret_cast<void *>(GetProcAddress(lib, s)); };
#else
    auto lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    auto sym = [&](const char * s) { return dlsym(lib, s); };
#endif
    CHECK(lib);
    auto get_meta = reinterpret_cast<kev_backend_meta (*)()>(sym("kev_backend_get_meta"));
    auto get_ops = reinterpret_cast<kev_backend_ops (*)()>(sym("kev_backend_get_ops"));
    CHECK(get_meta && get_ops && sym("kev_backend_get_chat_data") && sym("kev_backend_create") && sym("kev_backend_destroy"));
    auto meta = get_meta(); auto ops = get_ops();
    CHECK(meta.abi_version == KEV_BACKEND_ABI_VERSION && !std::strcmp(meta.name, "ik"));
    CHECK((meta.capabilities & KEV_BACKEND_CAP_KV_BUDGET) && !(meta.capabilities & KEV_BACKEND_CAP_BATCH_DECODE));
    CHECK(!ops.decode_multi_seq && !ops.decode_batch && !ops.vocab_opaque);
    kev_backend_t * b = nullptr; CHECK(!ops.create(&b) && b);
    kev_backend_params p{}; p.struct_size = sizeof(p); p.model_path = argv[2]; p.lm_head = 1;
    p.n_ctx = 256; p.n_batch = 64; p.n_ubatch = 4; p.n_seq_max = 4; p.n_threads = 4;
    p.lora_path = "unsupported"; CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "LoRA")); p.lora_path = nullptr;
    p.lm_head = 0; CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "LM head")); p.lm_head = 1;
    p.embeddings = 1; p.moe_offload = 1;
    p.kv_budget_auto = 1; CHECK(!ops.init(b, &p, err, sizeof(err)));
    CHECK(ops.n_ctx_seq_capacity(b) >= 256 && ops.n_batch(b) >= 32 && ops.vocab_n_tokens(b) > 0);
    int32_t ids[128]; int n = ops.tokenize(b, "The quick brown fox jumps over the lazy dog.", -1, true, false, ids, 128, err, sizeof(err)); CHECK(n >= 4);
    int32_t selected[] = {1, n - 1};
    kev_backend_decode_seq d{ids, n, 0, 0, selected, 2};
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    float a = 0, z = 0, tmp = 0;
    CHECK(!ops.read_logits(b, 1, ids[0], &a)); CHECK(!ops.read_logits(b, n - 1, ids[0], &z));
    CHECK(ops.read_logits(b, 0, ids[0], &tmp));
    CHECK(!ops.read_logits(b, -1, ids[0], &tmp) && tmp == z);
    CHECK(!ops.read_logits(b, -2, ids[0], &tmp) && tmp == a);
    CHECK(ops.read_logits(b, -3, ids[0], &tmp) && ops.read_logits(b, INT32_MIN, ids[0], &tmp));
    CHECK((meta.capabilities & KEV_BACKEND_CAP_HIDDEN_READ) && ops.read_hidden);
    std::vector<float> h1(ops.model_n_embd(b)), h2(h1.size());
    CHECK(!ops.read_hidden(b, 1, h1.data(), h1.size() * sizeof(float), err, sizeof(err)));
    CHECK(!ops.read_hidden(b, n - 1, h2.data(), h2.size() * sizeof(float), err, sizeof(err)));
    std::vector<float> neg(h1.size());
    CHECK(!ops.read_hidden(b, -1, neg.data(), neg.size() * sizeof(float), err, sizeof(err)) && neg == h2);
    CHECK(!ops.read_hidden(b, -2, neg.data(), neg.size() * sizeof(float), err, sizeof(err)) && neg == h1);
    CHECK(ops.read_hidden(b, -3, neg.data(), neg.size() * sizeof(float), err, sizeof(err)));
    FILE * reference = std::fopen(argv[3], "rb"); CHECK(reference);
    const int vocab = ops.vocab_n_tokens(b);
    std::vector<float> expected(vocab);
    for (int row : {1, n - 1}) {
        CHECK(std::fread(expected.data(), sizeof(float), vocab, reference) == size_t(vocab));
        for (int token = 0; token < vocab; ++token) {
            CHECK(!ops.read_logits(b, row, token, &tmp));
            CHECK(std::isfinite(tmp) && std::fabs(tmp - expected[token]) <= 1e-3f + 1e-3f * std::fabs(expected[token]));
        }
    }
    for (int row : {1, n - 1}) {
        CHECK(std::fread(expected.data(), sizeof(float), h1.size(), reference) == h1.size());
        const auto & actual = row == 1 ? h1 : h2;
        for (size_t i = 0; i < h1.size(); ++i) CHECK(std::isfinite(actual[i]) && std::fabs(actual[i] - expected[i]) <= 1e-3f + 1e-3f * std::fabs(expected[i]));
    }
    CHECK(std::fgetc(reference) == EOF); std::fclose(reference);
    CHECK(ops.read_hidden(b, 0, h2.data(), h2.size(), err, sizeof(err)));
    CHECK(ops.read_hidden(b, 1, h2.data(), h2.size() * sizeof(float) - 1, err, sizeof(err)));
    for (float v : h1) CHECK(std::isfinite(v));
    CHECK(std::isfinite(a) && std::isfinite(z));
    CHECK(!ops.seq_clear(b, 0));
    int32_t first[] = {1}; d.n_logits_pos = 1; d.logits_pos = first;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); CHECK(!ops.read_logits(b, 1, ids[0], &tmp));
    CHECK(!ops.read_hidden(b, 1, h2.data(), h2.size() * sizeof(float), err, sizeof(err)));
    for (size_t i = 0; i < h1.size(); ++i) CHECK(std::fabs(h1[i] - h2[i]) < 1e-4f);
    CHECK(std::fabs(a - tmp) < 1e-4f); CHECK(ops.read_logits(b, n - 1, ids[0], &tmp));
    CHECK(!ops.seq_clear(b, 0)); d.n_tokens = n - 1; d.n_logits_pos = 0; d.logits_pos = nullptr;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    CHECK(!ops.seq_clear(b, 1)); CHECK(!ops.seq_copy(b, 0, 1));
    int32_t last[] = {0}; d.tokens = ids + n - 1; d.n_tokens = 1; d.start_pos = n - 1; d.logits_pos = last; d.n_logits_pos = 1;
    d.seq = 1; CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); CHECK(!ops.read_logits(b, 0, ids[0], &a));
    CHECK(!ops.seq_clear(b, 1)); d.seq = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); CHECK(!ops.read_logits(b, 0, ids[0], &z)); std::fprintf(stderr, "copy logits: %.9g %.9g diff=%.9g\n", a, z, std::fabs(a-z)); CHECK(std::fabs(a-z) < 1e-4f);
    CHECK(!ops.seq_clear(b, 0) && !ops.seq_clear(b, 1));
    // Keep both continuations live, then compare to independently decoded prefixes.
    d.tokens = ids; d.n_tokens = n - 1; d.start_pos = 0; d.n_logits_pos = 0; d.logits_pos = nullptr; d.seq = 0;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); CHECK(!ops.seq_copy(b, 0, 1));
    d.tokens = ids + n - 1; d.n_tokens = 1; d.start_pos = n - 1; d.logits_pos = last; d.n_logits_pos = 1;
    d.seq = 1; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    std::vector<float> copied(vocab), independent(vocab);
    for (int token = 0; token < vocab; ++token) CHECK(!ops.read_logits(b, 0, token, &copied[token]));
    d.seq = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    for (int token = 0; token < vocab; ++token) CHECK(!ops.read_logits(b, 0, token, &independent[token]));
    CHECK(!ops.seq_clear(b, 0) && !ops.seq_clear(b, 1));
    d.tokens = ids; d.n_tokens = n - 1; d.start_pos = 0; d.n_logits_pos = 0; d.logits_pos = nullptr; d.seq = 0;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); d.seq = 1; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    d.tokens = ids + n - 1; d.n_tokens = 1; d.start_pos = n - 1; d.logits_pos = last; d.n_logits_pos = 1;
    d.seq = 1; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    float copy_diff = 0, slot_diff = 0;
    for (int token = 0; token < vocab; ++token) {
        CHECK(!ops.read_logits(b, 0, token, &tmp));
        copy_diff = std::fmax(copy_diff, std::fabs(copied[token] - tmp));
        CHECK(std::fabs(copied[token] - tmp) <= 1e-3f + 1e-3f * std::fabs(tmp));
    }
    d.seq = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    int changed = 0;
    for (int token = 0; token < vocab; ++token) {
        CHECK(!ops.read_logits(b, 0, token, &tmp));
        slot_diff = std::fmax(slot_diff, std::fabs(independent[token] - tmp));
        changed += std::fabs(independent[token] - tmp) > 1e-3f + 1e-3f * std::fabs(tmp);
    }
    std::fprintf(stderr, "copy vs independent prefix max diff: %.9g, second branch: %.9g (%d logits outside tolerance)\n", copy_diff, slot_diff, changed);
    CHECK(!ops.seq_clear(b, 0) && !ops.seq_clear(b, 1));
    d.tokens = ids; d.n_tokens = n - 1; d.start_pos = 0; d.n_logits_pos = 0; d.logits_pos = nullptr; d.seq = 1;
    CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); d.seq = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    d.tokens = ids + n - 1; d.n_tokens = 1; d.start_pos = n - 1; d.logits_pos = last; d.n_logits_pos = 1;
    d.seq = 1; CHECK(!ops.decode_seq(b, &d, err, sizeof(err))); d.seq = 0; CHECK(!ops.decode_seq(b, &d, err, sizeof(err)));
    float order_diff = 0;
    for (int token = 0; token < vocab; ++token) {
        CHECK(!ops.read_logits(b, 0, token, &tmp));
        order_diff = std::fmax(order_diff, std::fabs(independent[token] - tmp));
        CHECK(std::fabs(independent[token] - tmp) <= 1e-3f + 1e-3f * std::fabs(tmp));
    }
    std::fprintf(stderr, "second branch vs matching physical prefix order: %.9g\n", order_diff);
    CHECK(!ops.seq_clear(b, 0) && !ops.seq_clear(b, 1));
    // Fill the shared cache so a two-ubatch append succeeds once, then fails.
    std::vector<int32_t> fill(64, ids[0]);
    kev_backend_decode_seq f{fill.data(), 64, 0, 0, nullptr, 0};
    for (int pos = 0; pos < 248; pos += f.n_tokens) {
        f.start_pos = pos; f.n_tokens = std::min(64, 248 - pos);
        CHECK(!ops.decode_seq(b, &f, err, sizeof(err)));
    }
    f.seq = 1; f.start_pos = 0; f.n_tokens = 4;
    CHECK(!ops.decode_seq(b, &f, err, sizeof(err)));
    f.start_pos = 4; f.n_tokens = 8;
    CHECK(ops.decode_seq(b, &f, err, sizeof(err)) && std::strstr(err, "rolled back"));
    // A successful four-token append proves the first ubatch released its cells.
    f.n_tokens = 4; CHECK(!ops.decode_seq(b, &f, err, sizeof(err)));
    CHECK(!ops.seq_clear(b, 0) && !ops.seq_clear(b, 1));
    // Rollback of a copied sequence must not remove its shared prefix.
    f.seq = 0; f.start_pos = 0; f.n_tokens = 4;
    CHECK(!ops.decode_seq(b, &f, err, sizeof(err)) && !ops.seq_copy(b, 0, 1));
    f.seq = 2;
    for (int pos = 0; pos < 248; pos += f.n_tokens) {
        f.start_pos = pos; f.n_tokens = std::min(64, 248 - pos);
        CHECK(!ops.decode_seq(b, &f, err, sizeof(err)));
    }
    f.seq = 1; f.start_pos = 4; f.n_tokens = 8;
    CHECK(ops.decode_seq(b, &f, err, sizeof(err)) && std::strstr(err, "rolled back"));
    f.start_pos = 0; f.n_tokens = 1;
    CHECK(ops.decode_seq(b, &f, err, sizeof(err)) && std::strstr(err, "append"));
    CHECK(!ops.seq_clear(b, 2) && !ops.seq_clear(b, 1));
    f.seq = 0; f.start_pos = 0;
    CHECK(ops.decode_seq(b, &f, err, sizeof(err)) && std::strstr(err, "append"));
    f.start_pos = 4; f.logits_pos = last; f.n_logits_pos = 1;
    CHECK(!ops.decode_seq(b, &f, err, sizeof(err)) && !ops.read_logits(b, 0, ids[0], &tmp) && std::isfinite(tmp));
    CHECK(!ops.seq_clear(b, 0));
    ops.destroy(b);
    CHECK(!ops.create(&b)); p.embeddings = 0; p.kv_budget_auto = 0; p.kv_budget_bytes = 30000000; p.n_ctx = 1024;
    CHECK(!ops.init(b, &p, err, sizeof(err))); CHECK(ops.n_ctx_seq_capacity(b) == 256);
    ops.destroy(b);
    CHECK(!ops.create(&b)); p.embeddings = 0; p.kv_budget_auto = 0; p.kv_budget_bytes = 1;
    CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "budget"));
    p.kv_budget_bytes = 30000000; CHECK(!ops.init(b, &p, err, sizeof(err)));
    CHECK(ops.init(b, &p, err, sizeof(err)) && std::strstr(err, "already initialized"));
    CHECK(ops.n_ctx_seq_capacity(b) == 256); ops.destroy(b);
    std::printf("IK ABI, auto budget, output row indices, seq copy/clear: PASS\n");
    return 0;
}
