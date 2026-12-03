#include "kev_backend.h"
#include "kev_server_backend.h"
#include "kev_chat_data.h"
#include "llama.h"
#include "llama-ext.h"
#ifdef KEV_SENSENOVA_CUDA
#include "ggml-cuda.h"
#include "kev_cuda_probe.h"
#elif !defined(KEV_SENSENOVA_CPU)
#include "ggml-vulkan.h"
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    std::vector<int32_t> lengths;
    std::vector<uint8_t> outputs;
    std::vector<float> hidden;
    size_t hidden_rows = 0;
    int32_t outputs_max = 0;
    bool embeddings = false;
    bool capture_failed = false;
    bool poisoned = false;
    void reset() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        ctx = nullptr; model = nullptr; vocab = nullptr;
        lengths.clear(); outputs.clear(); hidden.clear(); hidden_rows = 0; outputs_max = 0;
        embeddings = false; capture_failed = false; poisoned = false;
    }
    ~Backend() { reset(); }
};
Backend * as_backend(kev_backend_t * b) { return reinterpret_cast<Backend *>(b); }
void error(char * out, size_t cap, const char * text) { if (out && cap) std::snprintf(out, cap, "%s", text); }
bool valid_seq(Backend * b, int32_t seq) { return b && b->ctx && !b->poisoned && seq >= 0 && size_t(seq) < b->lengths.size(); }

bool capture_hidden(ggml_tensor * t, bool ask, void * user) {
    auto b = static_cast<Backend *>(user);
    if (ask) return b->embeddings && !b->hidden.empty() && std::strcmp(t->name, "result_norm") == 0;
    const size_t width = size_t(llama_model_n_embd(b->model));
    if (!width || b->hidden_rows > b->hidden.size() / width || t->type != GGML_TYPE_F32 || t->ne[0] != int64_t(width) || t->ne[1] < 0 || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t) || size_t(t->ne[1]) > b->hidden.size() / width - b->hidden_rows) {
        b->capture_failed = true;
        return true;
    }
    const size_t count = size_t(t->ne[1]) * width;
    if (count) ggml_backend_tensor_get(t, b->hidden.data() + b->hidden_rows * width, 0, count * sizeof(float));
    b->hidden_rows += size_t(t->ne[1]);
    return true;
}

int create(kev_backend_t ** out) {
    if (!out) return 1;
    *out = reinterpret_cast<kev_backend_t *>(new (std::nothrow) Backend);
    return *out ? 0 : 1;
}
void destroy(kev_backend_t * b) { delete as_backend(b); }

#ifndef KEV_SENSENOVA_CPU
int check_device(ggml_backend_dev_t & device, char * err, size_t cap) {
    try {
#ifdef KEV_SENSENOVA_CUDA
        if (std::getenv("GGML_BACKEND_DISABLE_GPU")) { error(err, cap, "CUDA disabled"); return KEV_PROBE_UNAVAILABLE; }
        if (std::getenv("GGML_CUDA_DEVICES")) { error(err, cap, "GGML_CUDA_DEVICES is unsupported by this adapter"); return KEV_PROBE_ERROR; }
        const int enumeration = kev_cuda_enumerate(err, cap);
        if (enumeration != KEV_PROBE_READY) return enumeration;
        static std::once_flag once;
        std::call_once(once, [] { llama_backend_init(); });
        ggml_backend_reg_t reg = ggml_backend_cuda_reg();
        if (!reg || ggml_backend_reg_dev_count(reg) == 0) { error(err, cap, "CUDA registry initialization failed"); return KEV_PROBE_ERROR; }
        if (reg) for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            auto candidate = ggml_backend_reg_dev_get(reg, i);
            if (candidate && (ggml_backend_dev_type(candidate) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                              ggml_backend_dev_type(candidate) == GGML_BACKEND_DEVICE_TYPE_IGPU)) { device = candidate; break; }
        }
        if (!device) { error(err, cap, "CUDA registry has no GPU device"); return KEV_PROBE_ERROR; }
        ggml_backend_t probe = ggml_backend_dev_init(device, nullptr);
        if (!probe) { error(err, cap, "CUDA GPU initialization failed"); return KEV_PROBE_ERROR; }
        const bool is_cuda = ggml_backend_is_cuda(probe);
        ggml_backend_buffer_t buffer = is_cuda ? ggml_backend_alloc_buffer(probe, 256) : nullptr;
        const bool allocated = buffer != nullptr;
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_backend_free(probe);
        if (!is_cuda || !allocated) { error(err, cap, "CUDA GPU initialization failed"); return KEV_PROBE_ERROR; }
#else
        // Upstream labels explicitly selected software Vulkan devices as GPUs.
        // Do not allow that override to bypass physical GPU selection.
        if (std::getenv("GGML_DISABLE_VULKAN") || std::getenv("GGML_BACKEND_DISABLE_GPU")) { error(err, cap, "Vulkan disabled"); return KEV_PROBE_UNAVAILABLE; }
        if (std::getenv("GGML_VK_VISIBLE_DEVICES")) { error(err, cap, "GGML_VK_VISIBLE_DEVICES is unsupported by this adapter"); return KEV_PROBE_ERROR; }
        VkApplicationInfo app{}; app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; app.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ci.pApplicationInfo = &app;
        VkInstance vk_instance = VK_NULL_HANDLE;
        if (vkCreateInstance(&ci, nullptr, &vk_instance) != VK_SUCCESS) { error(err, cap, "cannot create Vulkan instance"); return KEV_PROBE_ERROR; }
        struct VkGuard { VkInstance instance; ~VkGuard() { vkDestroyInstance(instance, nullptr); } } vk_guard{vk_instance};
        uint32_t physical_count = 0;
        if (vkEnumeratePhysicalDevices(vk_instance, &physical_count, nullptr) != VK_SUCCESS) { error(err, cap, "cannot enumerate Vulkan physical devices"); return KEV_PROBE_ERROR; }
        if (!physical_count) { error(err, cap, "no Vulkan physical devices"); return KEV_PROBE_UNAVAILABLE; }
        std::vector<VkPhysicalDevice> physical(physical_count);
        if (vkEnumeratePhysicalDevices(vk_instance, &physical_count, physical.data()) != VK_SUCCESS) { error(err, cap, "cannot enumerate Vulkan physical devices"); return KEV_PROBE_ERROR; }

        static std::atomic<bool> registry_failed{false};
        if (registry_failed.load()) { error(err, cap, "Vulkan registry initialization failed"); return KEV_PROBE_ERROR; }
        ggml_backend_reg_t reg = ggml_backend_vk_reg();
        if (!reg) { registry_failed.store(true); error(err, cap, "Vulkan registry initialization failed"); return KEV_PROBE_ERROR; }
        static std::once_flag once;
        std::call_once(once, [] { llama_backend_init(); });
        if (reg) for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            auto candidate = ggml_backend_reg_dev_get(reg, i);
            const char * description = ggml_backend_dev_description(candidate);
            int gpu_matches = 0, other_matches = 0;
            for (uint32_t j = 0; description && j < physical_count; ++j) {
                VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(physical[j], &props);
                if (std::strcmp(description, props.deviceName)) continue;
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ++gpu_matches;
                else ++other_matches;
            }
            if (gpu_matches && !other_matches) { device = candidate; break; }
        }
        if (!device) { error(err, cap, "no Vulkan GPU device available"); return KEV_PROBE_UNAVAILABLE; }
        ggml_backend_t probe = ggml_backend_dev_init(device, nullptr);
        if (!probe) { error(err, cap, "Vulkan GPU initialization failed"); return KEV_PROBE_ERROR; }
        const bool is_vulkan = ggml_backend_is_vk(probe);
        ggml_backend_free(probe);
        if (!is_vulkan) { error(err, cap, "selected device is not Vulkan"); return KEV_PROBE_ERROR; }
#endif
        return KEV_PROBE_READY;
    } catch (...) { error(err, cap, "GPU initialization exception"); return KEV_PROBE_ERROR; }
}
#endif

int init(kev_backend_t * handle, const kev_backend_params * p, char * err, size_t cap) {
    Backend * b = as_backend(handle);
    try {
        if (!b || !p || p->struct_size < offsetof(kev_backend_params, lm_head) + sizeof(p->lm_head)) { error(err, cap, "invalid backend parameters"); return 1; }
        if (b->ctx || b->model) { error(err, cap, "backend already initialized"); return 1; }
        struct Guard { Backend * b; bool done = false; ~Guard() { if (!done) b->reset(); } } guard{b};
        if (!p->model_path || !*p->model_path) { error(err, cap, "model path required"); return 1; }
        if (p->lora_path && *p->lora_path && !p->lora_premerged) { error(err, cap, "LoRA is unsupported"); return 1; }
        if (!p->lm_head) { error(err, cap, "LM head is required"); return 1; }
        if (p->struct_size >= offsetof(kev_backend_params, kv_budget_auto) + sizeof(p->kv_budget_auto) && p->kv_budget_auto) { error(err, cap, "automatic KV budget is unsupported"); return 1; }
        const uint64_t budget = p->struct_size >= offsetof(kev_backend_params, kv_budget_bytes) + sizeof(p->kv_budget_bytes) ? p->kv_budget_bytes : 0;
        if (p->struct_size >= offsetof(kev_backend_params, moe_offload) + sizeof(p->moe_offload) && p->moe_offload) { error(err, cap, "MoE expert offload is unsupported"); return 1; }
#ifdef KEV_SENSENOVA_CPU
        if (p->struct_size >= offsetof(kev_backend_params, n_gpu_layers) + sizeof(p->n_gpu_layers) && p->n_gpu_layers != 0) { error(err, cap, "CPU backend requires zero n_gpu_layers"); return 1; }
#else
        if (p->struct_size < offsetof(kev_backend_params, n_gpu_layers) + sizeof(p->n_gpu_layers) || p->n_gpu_layers == 0) { error(err, cap, "GPU backend requires nonzero n_gpu_layers"); return 1; }
        ggml_backend_dev_t device = nullptr;
        if (check_device(device, err, cap) != KEV_PROBE_READY) return 1;
#endif

#ifdef KEV_SENSENOVA_CPU
        static std::once_flag once;
        std::call_once(once, [] { llama_backend_init(); });
        ggml_backend_dev_t devices[] = { nullptr };
#else
        ggml_backend_dev_t devices[] = { device, nullptr };
#endif
        auto mp = llama_model_default_params();
        mp.devices = devices;
#ifdef KEV_SENSENOVA_CPU
        mp.n_gpu_layers = 0;
#else
        mp.n_gpu_layers = p->n_gpu_layers;
#endif
        b->model = llama_model_load_from_file(p->model_path, mp);
        if (!b->model) { error(err, cap, "model load failed"); return 1; }
        char arch[64] = {};
        if (llama_model_meta_val_str(b->model, "general.architecture", arch, sizeof(arch)) < 0 || std::strcmp(arch, "sensenova_loop")) { error(err, cap, "only sensenova_loop is supported"); return 1; }
        b->vocab = llama_model_get_vocab(b->model);
        if (!b->vocab || llama_model_n_embd(b->model) <= 0 || llama_model_n_embd_out(b->model) != llama_model_n_embd(b->model)) { error(err, cap, "unsupported model dimensions or vocabulary"); return 1; }
        auto cp = llama_context_default_params();
        cp.n_ctx = p->n_ctx > 0 ? p->n_ctx : 2048;
        cp.n_seq_max = p->n_seq_max > 0 ? p->n_seq_max : 4;
        cp.n_batch = p->n_batch > 0 ? p->n_batch : 512;
        cp.n_ubatch = p->n_ubatch > 0 ? p->n_ubatch : 256;
        cp.n_outputs_max_per_seq = p->n_outputs_max_per_seq > 0 ? p->n_outputs_max_per_seq : 128;
        cp.n_threads = cp.n_threads_batch = p->n_threads > 0 ? p->n_threads : int32_t(std::max(1u, std::thread::hardware_concurrency()));
        cp.embeddings = false;
        b->embeddings = p->embeddings != 0;
        if (b->embeddings) { cp.cb_eval = capture_hidden; cp.cb_eval_user_data = b; }
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.kv_unified = true;
#ifdef KEV_SENSENOVA_CPU
        cp.offload_kqv = false;
        cp.op_offload = false;
#endif
        b->ctx = llama_init_from_model(b->model, cp);
        if (!b->ctx || !llama_get_memory(b->ctx)) { error(err, cap, "context initialization failed"); return 1; }
        if (budget) {
            uint64_t bytes = 0;
            for (const auto & item : llama_get_memory_breakdown(b->ctx)) {
                if (item.second.context > std::numeric_limits<uint64_t>::max() - bytes) { error(err, cap, "context memory breakdown overflow"); return 1; }
                bytes += static_cast<uint64_t>(item.second.context);
            }
            if (!bytes) { error(err, cap, "context memory breakdown unavailable"); return 1; }
            if (bytes > budget) { error(err, cap, "fixed context exceeds KV budget"); return 1; }
        }
        if (llama_n_ctx_seq(b->ctx) > INT32_MAX || llama_n_batch(b->ctx) > INT32_MAX || llama_n_seq_max(b->ctx) > INT32_MAX) { error(err, cap, "context dimensions exceed ABI limits"); return 1; }
        b->lengths.assign(llama_n_seq_max(b->ctx), 0);
        b->outputs_max = int32_t(std::min(cp.n_outputs_max_per_seq, llama_n_batch(b->ctx)));
        guard.done = true;
        return 0;
    } catch (const std::exception & e) { error(err, cap, e.what()); return 1; }
    catch (...) { error(err, cap, "initialization exception"); return 1; }
}

int decode(kev_backend_t * handle, const kev_backend_decode_seq * d, char * err, size_t cap) {
    Backend * b = as_backend(handle);
    bool started = false;
    try {
        if (b) b->outputs.clear();
        if (!d || !valid_seq(b, d->seq) || !d->tokens || d->n_tokens <= 0 || uint32_t(d->n_tokens) > llama_n_batch(b->ctx) || d->start_pos != b->lengths[d->seq] || int64_t(d->start_pos) + d->n_tokens > llama_n_ctx_seq(b->ctx) || d->n_logits_pos < 0 || (d->n_logits_pos && !d->logits_pos)) { error(err, cap, "invalid decode request, sequence position, or poisoned context"); return 1; }
        b->outputs.assign(d->n_tokens, 0);
        for (int32_t i = 0; i < d->n_logits_pos; ++i) {
            int32_t pos = d->logits_pos[i];
            if (pos < 0 || pos >= d->n_tokens) { b->outputs.clear(); error(err, cap, "output position out of range"); return 1; }
            b->outputs[pos] = 1;
        }
        const size_t n_outputs = size_t(std::count(b->outputs.begin(), b->outputs.end(), uint8_t(1)));
        if (n_outputs > size_t(b->outputs_max)) { b->outputs.clear(); error(err, cap, "too many outputs"); return 1; }
        const int32_t n_vocab = llama_vocab_n_tokens(b->vocab);
        for (int32_t i = 0; i < d->n_tokens; ++i) if (d->tokens[i] < 0 || d->tokens[i] >= n_vocab) { b->outputs.clear(); error(err, cap, "token out of range"); return 1; }
        const size_t width = size_t(llama_model_n_embd(b->model));
        if (n_outputs > std::numeric_limits<size_t>::max() / width) { b->outputs.clear(); error(err, cap, "hidden output size overflow"); return 1; }
        b->hidden_rows = 0; b->capture_failed = false;
        b->hidden.assign(b->embeddings ? n_outputs * width : 0, 0.0f);
        std::vector<llama_pos> pos(d->n_tokens);
        std::vector<int32_t> counts(d->n_tokens, 1);
        std::vector<llama_seq_id> ids(d->n_tokens, d->seq);
        std::vector<llama_seq_id *> ptrs(d->n_tokens);
        std::vector<int8_t> flags(b->outputs.begin(), b->outputs.end());
        for (int32_t i = 0; i < d->n_tokens; ++i) { pos[i] = d->start_pos + i; ptrs[i] = &ids[i]; }
        llama_batch batch{};
        batch.n_tokens = d->n_tokens; batch.token = const_cast<llama_token *>(d->tokens);
        batch.pos = pos.data(); batch.n_seq_id = counts.data(); batch.seq_id = ptrs.data(); batch.logits = flags.data();
        started = true;
        int rc = llama_decode(b->ctx, batch);
        if (rc != 0) {
            b->outputs.clear();
            if (rc == 1 || rc == -1) {
                llama_synchronize(b->ctx);
                if (llama_memory_seq_rm(llama_get_memory(b->ctx), d->seq, -1, -1)) {
                    b->lengths[d->seq] = 0;
                    error(err, cap, "decode failed; target sequence cleared"); return 1;
                }
            }
            b->poisoned = true; error(err, cap, "decode failed; context unusable, recreate backend"); return 1;
        }
        if (b->embeddings && (b->capture_failed || b->hidden_rows != n_outputs)) {
            b->outputs.clear();
            llama_synchronize(b->ctx);
            if (!llama_memory_seq_rm(llama_get_memory(b->ctx), d->seq, -1, -1)) {
                b->poisoned = true; error(err, cap, "hidden capture failed; context unusable"); return 1;
            }
            b->lengths[d->seq] = 0; error(err, cap, "hidden capture failed; target sequence cleared"); return 1;
        }
        b->lengths[d->seq] += d->n_tokens;
        return 0;
    } catch (...) {
        if (b) { b->outputs.clear(); if (started) b->poisoned = true; }
        error(err, cap, started ? "decode exception; context unusable, recreate backend" : "decode exception"); return 1;
    }
}

int32_t output_row(Backend * b, int32_t idx) {
    if (!b || !b->ctx || b->poisoned) return -1;
    if (idx >= 0) return size_t(idx) < b->outputs.size() && b->outputs[idx] ? idx : -1;
    int64_t n = -int64_t(idx);
    for (size_t i = b->outputs.size(); i > 0; --i) if (b->outputs[i - 1] && --n == 0) return int32_t(i - 1);
    return -1;
}
int hidden(kev_backend_t * handle, int32_t idx, float * out, size_t out_cap, char * err, size_t cap) {
    Backend * b = as_backend(handle);
    int32_t row = output_row(b, idx);
    if (row < 0 || !b->embeddings || !out || out_cap < size_t(llama_model_n_embd(b->model)) * sizeof(float)) { error(err, cap, "invalid hidden output request"); return 1; }
    const size_t width = size_t(llama_model_n_embd(b->model));
    const size_t ordinal = size_t(std::count(b->outputs.begin(), b->outputs.begin() + row, uint8_t(1)));
    std::memcpy(out, b->hidden.data() + ordinal * width, width * sizeof(float)); return 0;
}
int logits(kev_backend_t * handle, int32_t idx, int32_t token, float * out) {
    Backend * b = as_backend(handle); int32_t row = output_row(b, idx);
    if (row < 0 || !out || token < 0 || token >= llama_vocab_n_tokens(b->vocab)) return 1;
    try { float * p = llama_get_logits_ith(b->ctx, row); if (!p) return 1; *out = p[token]; return 0; }
    catch (...) { b->poisoned = true; return 1; }
}
int clear(kev_backend_t * handle, int32_t seq) {
    Backend * b = as_backend(handle); if (!valid_seq(b, seq)) return 1;
    try { llama_synchronize(b->ctx); if (!llama_memory_seq_rm(llama_get_memory(b->ctx), seq, -1, -1)) { b->poisoned = true; return 1; } b->lengths[seq] = 0; return 0; }
    catch (...) { b->poisoned = true; return 1; }
}
int copy(kev_backend_t * handle, int32_t src, int32_t dst) {
    Backend * b = as_backend(handle); if (!valid_seq(b, src) || !valid_seq(b, dst)) return 1;
    if (src == dst) return 0;
    // The pinned hybrid backend produces different continuations after copying
    // a live recurrent state on the tested SenseNova model. Fail closed.
    if (b->lengths[src]) return 1;
    try {
        llama_synchronize(b->ctx);
        auto mem = llama_get_memory(b->ctx);
        if (!llama_memory_seq_rm(mem, dst, -1, -1)) { b->poisoned = true; return 1; }
        b->lengths[dst] = 0; return 0;
    } catch (...) { b->poisoned = true; return 1; }
}
int32_t vocab_size(kev_backend_t * h) { auto b = as_backend(h); return b && b->vocab ? llama_vocab_n_tokens(b->vocab) : 0; }
int32_t context_size(kev_backend_t * h) { auto b = as_backend(h); return b && b->ctx ? int32_t(llama_n_ctx_seq(b->ctx)) : 0; }
int32_t batch_size(kev_backend_t * h) { auto b = as_backend(h); return b && b->ctx ? int32_t(llama_n_batch(b->ctx)) : 0; }
int32_t embedding_size(kev_backend_t * h) { auto b = as_backend(h); return b && b->model ? llama_model_n_embd(b->model) : 0; }
int32_t threads(kev_backend_t * h) { auto b = as_backend(h); return b && b->ctx ? llama_n_threads(b->ctx) : 0; }
int32_t batch_threads(kev_backend_t * h) { auto b = as_backend(h); return b && b->ctx ? llama_n_threads_batch(b->ctx) : 0; }
int32_t tokenize(kev_backend_t * h, const char * text, int32_t len, bool add, bool special, int32_t * out, int32_t cap, char * err, size_t err_cap) {
    try {
        auto b = as_backend(h);
        if (!b || !b->vocab || !text || cap < 0 || (cap && !out)) { error(err, err_cap, "invalid tokenize request"); return -1; }
        if (len < 0) { size_t n = std::strlen(text); if (n > INT32_MAX) return -1; len = int32_t(n); }
        return llama_tokenize(b->vocab, text, len, out, cap, add, special);
    } catch (...) { error(err, err_cap, "tokenizer exception"); return -1; }
}
int32_t count_tokens(kev_backend_t * h, const char * text) { int32_t n = tokenize(h, text, -1, false, false, nullptr, 0, nullptr, 0); return n < 0 && n != INT32_MIN ? -n : n; }
int32_t special_id(kev_backend_t * h, const char * text) {
    try {
        if (!text) return -1;
        int32_t n = tokenize(h, text, -1, false, true, nullptr, 0, nullptr, 0);
        if (n >= 0 || n == INT32_MIN) return -1;
        std::vector<int32_t> ids(size_t(-n), 0);
        n = tokenize(h, text, -1, false, true, ids.data(), int32_t(ids.size()), nullptr, 0);
        return n > 0 ? ids[n - 1] : -1;
    } catch (...) { return -1; }
}
} // namespace

extern "C" {
#ifndef KEV_SENSENOVA_CPU
KEV_BACKEND_API int kev_backend_probe_v1(void) {
    ggml_backend_dev_t device = nullptr;
    return check_device(device, nullptr, 0);
}
#endif
KEV_BACKEND_API kev_backend_meta kev_backend_get_meta() {
#ifdef KEV_SENSENOVA_CUDA
    const char * name = "sensenova-cuda";
#elif defined(KEV_SENSENOVA_CPU)
    const char * name = "sensenova-cpu";
#else
    const char * name = "sensenova-vulkan";
#endif
#ifdef KEV_SENSENOVA_CPU
    const char * device = "cpu";
#else
    const char * device = "gpu";
#endif
    return {KEV_BACKEND_ABI_VERSION, name, device, "experimental-5fa320cc", KEV_BACKEND_CAP_HIDDEN_READ | KEV_BACKEND_CAP_LOGITS_READ | KEV_BACKEND_CAP_KV_BUDGET, sizeof(kev_backend_meta)};
}
KEV_BACKEND_API kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{}; ops.struct_size = sizeof(ops);
    ops.create = create; ops.destroy = destroy; ops.init = init; ops.decode_seq = decode;
    ops.read_hidden = hidden; ops.read_logits = logits; ops.seq_clear = clear; ops.seq_copy = copy;
    ops.vocab_n_tokens = vocab_size; ops.n_ctx_seq_capacity = context_size; ops.n_batch = batch_size;
    ops.model_n_embd = embedding_size; ops.threads = threads; ops.threads_batch = batch_threads;
    ops.tokenize = tokenize; ops.count_tokens = count_tokens; ops.special_token_id = special_id;
    return ops;
}
KEV_BACKEND_API kev_backend_t * kev_backend_create() { kev_backend_t * b = nullptr; create(&b); return b; }
KEV_BACKEND_API void kev_backend_destroy(kev_backend_t * b) { destroy(b); }
KEV_BACKEND_API int kev_backend_get_chat_data(kev_backend_t * h, int kind, char * out, size_t cap, size_t * needed, char * err, size_t err_cap) {
    auto b = as_backend(h);
    return kev_get_chat_data(b ? b->model : nullptr, kind, out, cap, needed, err, err_cap);
}
}
