#include "kev_backend.h"
#include "kev_backend_ik_budget.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Backend {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t seq_max = 0;
    std::vector<uint8_t> outputs;
    std::vector<float> hidden;
    size_t hidden_rows = 0;
    bool capture_hidden = false;
    bool capture_failed = false;
    bool poisoned = false;
    void reset() {
        if (ctx) llama_free(ctx);
        if (model) llama_free_model(model);
        ctx = nullptr; model = nullptr; vocab = nullptr; seq_max = 0;
        outputs.clear(); hidden.clear(); hidden_rows = 0;
        capture_hidden = false; capture_failed = false; poisoned = false;
    }
    ~Backend() { reset(); }
};
Backend * impl(kev_backend_t * b) { return reinterpret_cast<Backend *>(b); }
void error(char * dst, size_t cap, const char * msg) { if (dst && cap) std::snprintf(dst, cap, "%s", msg); }
void log_filter(ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(text, stderr); }

int capture_norm(ggml_tensor * t, bool ask, void * user_data) {
    Backend * k = static_cast<Backend *>(user_data);
    if (ask) return k->capture_hidden && !k->hidden.empty() && std::strcmp(t->name, "result_norm") == 0;
    const size_t width = size_t(llama_model_n_embd(k->model));
    if (!width || k->hidden_rows > k->hidden.size() / width || t->type != GGML_TYPE_F32 || t->ne[0] != int64_t(width) || t->ne[1] < 0 ||
        t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t) ||
        size_t(t->ne[1]) > k->hidden.size() / width - k->hidden_rows) {
        k->capture_failed = true;
        return 1;
    }
    const size_t count = size_t(t->ne[1]) * width;
    if (count) ggml_backend_tensor_get(t, k->hidden.data() + k->hidden_rows * width, 0, count * sizeof(float));
    k->hidden_rows += size_t(t->ne[1]);
    return 1;
}

int create(kev_backend_t ** out) {
    if (!out) return 1;
    *out = reinterpret_cast<kev_backend_t *>(new (std::nothrow) Backend);
    return *out ? 0 : 1;
}
void destroy(kev_backend_t * b) { delete impl(b); }

int init(kev_backend_t * b, const kev_backend_params * p, char * err, size_t cap) {
    try {
        Backend * k = impl(b);
        if (!k || !p || p->struct_size < offsetof(kev_backend_params, lm_head) + sizeof(p->lm_head)) { error(err, cap, "invalid backend parameters"); return 1; }
        if (k->model || k->ctx) { error(err, cap, "backend already initialized"); return 1; }
        struct InitGuard { Backend * k; bool done = false; ~InitGuard() { if (!done) k->reset(); } } guard{k};
        if (!p->model_path || !*p->model_path) { error(err, cap, "model path required"); return 1; }
        if (p->lora_path && *p->lora_path && !p->lora_premerged) { error(err, cap, "IK backend does not support LoRA adapters"); return 1; }
        if (!p->lm_head) { error(err, cap, "IK backend requires the LM head"); return 1; }
        if (p->struct_size >= offsetof(kev_backend_params, n_gpu_layers) + sizeof(p->n_gpu_layers) && p->n_gpu_layers) { error(err, cap, "IK backend is CPU-only"); return 1; }
        static std::once_flag once;
        std::call_once(once, [] { llama_backend_init(); llama_log_set(log_filter, nullptr); });
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        k->model = llama_model_load_from_file(p->model_path, mp);
        if (!k->model) { error(err, cap, "IK failed to load model"); return 1; }
        const char * arch = llama_model_arch_string(k->model);
        if (!arch || (std::strcmp(arch, "bitnet") && std::strcmp(arch, "bitnet-25") && std::strcmp(arch, "bitnet-b1.58"))) { error(err, cap, "IK plugin currently supports BitNet decoder models only"); return 1; }
        k->vocab = llama_model_get_vocab(k->model);
        k->seq_max = p->n_seq_max > 0 ? p->n_seq_max : 4;
        auto cp = llama_context_default_params();
        cp.n_ctx = p->n_ctx > 0 ? p->n_ctx : 2048;
        cp.n_batch = p->n_batch > 0 ? p->n_batch : 512;
        cp.n_ubatch = p->n_ubatch > 0 ? p->n_ubatch : 256;
        cp.n_seq_max = k->seq_max;
        cp.n_threads = cp.n_threads_batch = p->n_threads > 0 ? p->n_threads : std::max(1u, std::thread::hardware_concurrency());
        cp.embeddings = false;
        k->capture_hidden = p->embeddings != 0;
        if (k->capture_hidden) { cp.cb_eval = capture_norm; cp.cb_eval_user_data = k; }
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        uint64_t limit = 0;
        std::string message;
        if (p->struct_size >= offsetof(kev_backend_params, kv_budget_bytes) + sizeof(p->kv_budget_bytes)) limit = p->kv_budget_bytes;
        const bool auto_budget = p->struct_size >= offsetof(kev_backend_params, kv_budget_auto) + sizeof(p->kv_budget_auto) && p->kv_budget_auto;
        if (auto_budget) {
            gguf_context * metadata = gguf_init_from_file(p->model_path, {true, nullptr});
            if (!metadata) { error(err, cap, "cannot read GGUF metadata for IK auto budget"); return 1; }
            const bool split = gguf_find_key(metadata, "split.count") >= 0 || gguf_find_key(metadata, "split.no") >= 0;
            gguf_free(metadata);
            if (split) { error(err, cap, "IK auto budget does not support split GGUF models"); return 1; }
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(p->model_path, ec);
            if (ec || bytes < 4) { error(err, cap, "cannot determine GGUF file size for IK auto budget"); return 1; }
            limit = bytes / 4;
        }
        // IK uses one unified cache and pads n_ctx to 32 or 256 cells.
        const uint32_t step = cp.flash_attn ? 256 : 32;
        if (uint64_t(cp.n_ctx) + step - 1 > UINT32_MAX) { error(err, cap, "context size overflows IK alignment"); return 1; }
        const uint32_t upper = (cp.n_ctx + step - 1) / step;
        auto check = [&](uint32_t units, bool keep, uint64_t & bytes) {
            cp.n_ctx = units * step;
            k->ctx = llama_init_from_model(k->model, cp);
            if (!k->ctx) {
                std::fprintf(stderr, "[kev-ik] context initialization failed at n_ctx=%u; trying smaller configurations\n", cp.n_ctx);
                return kev_ik::BudgetCheck::init_failed;
            }
            if (llama_n_ctx(k->ctx) != cp.n_ctx) { message = "IK context alignment failed"; return kev_ik::BudgetCheck::error; }
            const llama_context * contexts[] = {k->ctx};
            int32_t n = llama_memory_breakdown(contexts, 1, nullptr, 0, nullptr, 0);
            if (n <= 0 || n > 1024) { message = "IK context memory breakdown unavailable"; return kev_ik::BudgetCheck::error; }
            std::vector<llama_memory_row> rows(n);
            if (llama_memory_breakdown(contexts, 1, nullptr, 0, rows.data(), n) != n) { message = "IK context memory breakdown changed"; return kev_ik::BudgetCheck::error; }
            bytes = 0;
            for (const auto & row : rows) {
                if (row.context > UINT64_MAX - bytes) { message = "IK context memory size overflow"; return kev_ik::BudgetCheck::error; }
                bytes += row.context;
            }
            if (!keep || bytes > limit) { llama_free(k->ctx); k->ctx = nullptr; }
            return kev_ik::BudgetCheck::ok;
        };
        if (!limit) {
            k->ctx = llama_init_from_model(k->model, cp);
            if (!k->ctx) { error(err, cap, "IK context initialization failed"); return 1; }
        } else {
            uint64_t bytes = 0;
            uint32_t selected = 0;
            const auto result = kev_ik::select_budget(upper, limit, check, selected, bytes);
            if (result == kev_ik::BudgetCheck::error) { error(err, cap, message.c_str()); return 1; }
            if (!selected) { error(err, cap, result == kev_ik::BudgetCheck::init_failed ? "IK context initialization failed or minimum context exceeds budget" : "IK minimum context exceeds budget"); return 1; }
            std::fprintf(stderr, "[kev-ik] context buffers including output: %llu bytes, budget %llu, n_ctx %u\n", (unsigned long long) bytes, (unsigned long long) limit, selected * step);
        }
        std::fprintf(stderr, "[kev-ik] unified KV cache: %u cells shared across %d sequences; per-sequence capacity is an upper bound, not a reservation; KV layout may change logits\n", llama_n_ctx(k->ctx), k->seq_max);
        guard.done = true;
        return 0;
    } catch (const std::exception & e) { error(err, cap, e.what()); return 1; }
    catch (...) { error(err, cap, "IK init failed with an unknown exception"); return 1; }
}

int decode_seq(kev_backend_t * b, const kev_backend_decode_seq * d, char * err, size_t cap) {
    Backend * k = impl(b);
    bool started = false;
    auto rollback = [&] {
        if (!started) return;
        try {
            llama_synchronize(k->ctx);
            if (!llama_kv_cache_seq_rm(k->ctx, d->seq, d->start_pos, d->start_pos + d->n_tokens)) k->poisoned = true;
        } catch (...) { k->poisoned = true; }
    };
    try {
        if (k) k->outputs.clear();
        if (!k || !k->ctx || k->poisoned || !d || !d->tokens || d->n_tokens <= 0 || d->n_tokens > (int32_t) llama_n_batch(k->ctx) || d->seq < 0 || d->seq >= k->seq_max || d->start_pos < 0 || int64_t(d->start_pos) + d->n_tokens > llama_n_ctx(k->ctx) || d->n_logits_pos < 0 || (d->n_logits_pos && !d->logits_pos)) { error(err, cap, "invalid IK decode request or poisoned context"); return 1; }
        if (llama_kv_cache_seq_pos_min(k->ctx, d->seq) >= 0 && llama_kv_cache_seq_pos_max(k->ctx, d->seq) >= d->start_pos) { error(err, cap, "IK decode must append after existing sequence positions"); return 1; }
        k->outputs.assign(d->n_tokens, 0);
        for (int32_t i = 0; i < d->n_logits_pos; ++i) {
            if (d->logits_pos[i] < 0 || d->logits_pos[i] >= d->n_tokens) { error(err, cap, "output position out of range"); k->outputs.clear(); return 1; }
            k->outputs[d->logits_pos[i]] = 1;
        }
        const int32_t nv = llama_vocab_n_tokens(k->vocab);
        for (int32_t i = 0; i < d->n_tokens; ++i) if (d->tokens[i] < 0 || d->tokens[i] >= nv) { error(err, cap, "token id out of range"); k->outputs.clear(); return 1; }
        const size_t n_outputs = std::count(k->outputs.begin(), k->outputs.end(), uint8_t(1));
        const int32_t width = llama_model_n_embd(k->model);
        if (width <= 0 || n_outputs > std::numeric_limits<size_t>::max() / size_t(width)) { k->outputs.clear(); error(err, cap, "invalid IK hidden-state size"); return 1; }
        k->hidden_rows = 0; k->capture_failed = false;
        k->hidden.assign(k->capture_hidden ? n_outputs * size_t(width) : 0, 0.0f);
        std::vector<llama_pos> positions(d->n_tokens);
        std::vector<int32_t> counts(d->n_tokens, 1);
        std::vector<llama_seq_id> seqs(d->n_tokens, d->seq);
        std::vector<llama_seq_id *> seq_ptrs(d->n_tokens);
        std::vector<int8_t> flags(k->outputs.begin(), k->outputs.end());
        for (int32_t i = 0; i < d->n_tokens; ++i) {
            positions[i] = d->start_pos + i; seq_ptrs[i] = &seqs[i];
        }
        llama_batch batch{};
        batch.n_tokens = d->n_tokens; batch.token = const_cast<llama_token *>(d->tokens);
        batch.pos = positions.data(); batch.n_seq_id = counts.data(); batch.seq_id = seq_ptrs.data(); batch.logits = flags.data();
        started = true;
        int rc = llama_decode(k->ctx, batch);
        if (rc) {
            if (rc == 1) rollback(); else k->poisoned = true;
            k->outputs.clear(); error(err, cap, k->poisoned ? "IK decode failed; context unusable" : "IK decode failed; target sequence range rolled back"); return 1;
        }
        if (k->capture_hidden && (k->capture_failed || k->hidden_rows != n_outputs)) { rollback(); k->outputs.clear(); error(err, cap, k->poisoned ? "IK hidden-state capture and KV rollback failed, context unusable" : "IK hidden-state capture failed; target sequence range rolled back"); return 1; }
        return 0;
    } catch (const std::exception & e) { if (k) { if (started) k->poisoned = true; k->outputs.clear(); } error(err, cap, started ? "IK decode exception; context unusable" : e.what()); return 1; }
    catch (...) { if (k) { if (started) k->poisoned = true; k->outputs.clear(); } error(err, cap, started ? "IK decode exception; context unusable" : "IK decode exception"); return 1; }
}
int32_t output_row(Backend * k, int32_t idx) {
    if (!k || !k->ctx || k->poisoned) return -1;
    if (idx >= 0) return size_t(idx) < k->outputs.size() && k->outputs[idx] ? idx : -1;
    int64_t remaining = -int64_t(idx);
    for (size_t i = k->outputs.size(); i > 0; --i) if (k->outputs[i - 1] && --remaining == 0) return int32_t(i - 1);
    return -1;
}
int hidden(kev_backend_t * b, int32_t idx, float * out, size_t out_cap, char * err, size_t cap) {
    Backend * k = impl(b);
    const int32_t batch_row = output_row(k, idx);
    if (batch_row < 0 || !k->capture_hidden || !out || out_cap < size_t(llama_model_n_embd(k->model)) * sizeof(float)) { error(err, cap, "invalid IK hidden-state request"); return 1; }
    const size_t width = size_t(llama_model_n_embd(k->model));
    const size_t row = std::count(k->outputs.begin(), k->outputs.begin() + batch_row, uint8_t(1));
    std::memcpy(out, k->hidden.data() + row * width, width * sizeof(float));
    return 0;
}
int logits(kev_backend_t * b, int32_t idx, int32_t token, float * out) {
    Backend * k = impl(b);
    const int32_t batch_row = output_row(k, idx);
    if (batch_row < 0 || !out || token < 0 || token >= llama_vocab_n_tokens(k->vocab)) return 1;
    float * values = llama_get_logits_ith(k->ctx, batch_row);
    if (!values) return 1;
    *out = values[token]; return 0;
}
int clear(kev_backend_t * b, int32_t seq) { Backend * k = impl(b); try { return !k || !k->ctx || k->poisoned || seq < 0 || seq >= k->seq_max || !llama_kv_cache_seq_rm(k->ctx, seq, 0, -1); } catch (...) { if (k) k->poisoned = true; return 1; } }
int copy(kev_backend_t * b, int32_t src, int32_t dst) { Backend * k = impl(b); if (!k || !k->ctx || k->poisoned || src < 0 || dst < 0 || src >= k->seq_max || dst >= k->seq_max) return 1; try { llama_kv_cache_seq_cp(k->ctx, src, dst, 0, -1); return 0; } catch (...) { k->poisoned = true; return 1; } }
int32_t n_vocab(kev_backend_t * b) { Backend * k = impl(b); return k && k->vocab ? llama_vocab_n_tokens(k->vocab) : 0; }
int32_t n_ctx(kev_backend_t * b) { Backend * k = impl(b); return k && k->ctx ? llama_n_ctx(k->ctx) : 0; }
int32_t n_batch(kev_backend_t * b) { Backend * k = impl(b); return k && k->ctx ? llama_n_batch(k->ctx) : 0; }
int32_t n_embd(kev_backend_t * b) { Backend * k = impl(b); return k && k->model ? llama_model_n_embd(k->model) : 0; }
int32_t threads(kev_backend_t * b) { Backend * k = impl(b); return k && k->ctx ? llama_n_threads(k->ctx) : 0; }
int32_t threads_batch(kev_backend_t * b) { Backend * k = impl(b); return k && k->ctx ? llama_n_threads_batch(k->ctx) : 0; }
int32_t tokenize(kev_backend_t * b, const char * text, int32_t len, bool add, bool special, int32_t * out, int32_t cap, char * err, size_t err_cap) {
    try {
        Backend * k = impl(b);
        if (!k || !k->vocab || !text || cap < 0 || (cap && !out)) { error(err, err_cap, "invalid tokenizer request"); return -1; }
        if (len < 0) { size_t n = std::strlen(text); if (n > INT32_MAX) return -1; len = int32_t(n); }
        return llama_vocab_tokenize(k->vocab, text, len, out, cap, add, special);
    } catch (...) { error(err, err_cap, "IK tokenizer exception"); return -1; }
}
int32_t count_tokens(kev_backend_t * b, const char * text) {
    int32_t n = tokenize(b, text, -1, false, false, nullptr, 0, nullptr, 0);
    return n < 0 && n != INT32_MIN ? -n : n;
}
int32_t special_id(kev_backend_t * b, const char * text) {
    try {
        if (!text) return -1;
        int32_t n = tokenize(b, text, -1, false, true, nullptr, 0, nullptr, 0);
        if (n >= 0 || n == INT32_MIN) return -1;
        std::vector<int32_t> tokens(size_t(-n), 0);
        n = tokenize(b, text, -1, false, true, tokens.data(), int32_t(tokens.size()), nullptr, 0);
        return n > 0 ? tokens[n - 1] : -1;
    } catch (...) { return -1; }
}
} // namespace

extern "C" {
KEV_BACKEND_API int kev_backend_get_chat_data(kev_backend_t * b, int kind, char * out, size_t cap, size_t * needed, char * err, size_t err_cap) {
    try {
        Backend * k = impl(b);
        if (needed) *needed = 0;
        if (!k || !k->model || !needed) { error(err, err_cap, "model not initialized or needed is null"); return 1; }
        std::string value;
        if (kind == KEV_BACKEND_CHAT_TEMPLATE) {
            const char * tmpl = llama_model_chat_template(k->model, nullptr);
            if (!tmpl || !*tmpl) { error(err, err_cap, "model has no default GGUF chat template"); return 1; }
            value = tmpl;
        } else if (kind == KEV_BACKEND_CHAT_BOS || kind == KEV_BACKEND_CHAT_EOS) {
            llama_token token = kind == KEV_BACKEND_CHAT_BOS ? llama_vocab_bos(k->vocab) : llama_vocab_eos(k->vocab);
            if (token != LLAMA_TOKEN_NULL) {
                int n = llama_token_to_piece_vocab(k->vocab, token, nullptr, 0, 0, true);
                if (n == INT32_MIN || n > 0) { error(err, err_cap, "invalid special token size"); return 1; }
                value.resize(size_t(-n));
                if (n && llama_token_to_piece_vocab(k->vocab, token, &value[0], -n, 0, true) != -n) { error(err, err_cap, "special token conversion failed"); return 1; }
            }
        } else { error(err, err_cap, "unknown chat data kind"); return 1; }
        *needed = value.size() + 1;
        if (!out || cap < *needed) return 2;
        std::memcpy(out, value.c_str(), *needed); return 0;
    } catch (...) { error(err, err_cap, "IK chat metadata exception"); return 1; }
}
KEV_BACKEND_API kev_backend_meta kev_backend_get_meta() { return {KEV_BACKEND_ABI_VERSION, "ik", "cpu", "ik-1180df7", KEV_BACKEND_CAP_SEQ_MEMORY | KEV_BACKEND_CAP_HIDDEN_READ | KEV_BACKEND_CAP_LOGITS_READ | KEV_BACKEND_CAP_KV_BUDGET, sizeof(kev_backend_meta)}; }
KEV_BACKEND_API kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{}; ops.struct_size = sizeof(ops);
    ops.create = create; ops.destroy = destroy; ops.init = init; ops.decode_seq = decode_seq;
    ops.seq_clear = clear; ops.seq_copy = copy; ops.read_logits = logits; ops.read_hidden = hidden;
    ops.vocab_n_tokens = n_vocab; ops.n_ctx_seq_capacity = n_ctx; ops.count_tokens = count_tokens;
    ops.model_n_embd = n_embd; ops.threads = threads; ops.threads_batch = threads_batch;
    ops.tokenize = tokenize; ops.special_token_id = special_id; ops.n_batch = n_batch;
    return ops;
}
KEV_BACKEND_API kev_backend_t * kev_backend_create() { kev_backend_t * out = nullptr; create(&out); return out; }
KEV_BACKEND_API void kev_backend_destroy(kev_backend_t * b) { destroy(b); }
}
