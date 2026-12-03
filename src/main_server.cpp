// main_server.cpp — M4: TypeSafe 兼容 HTTP 服务 (POST /v1/systemone, GET /v1/models)
//
// 用法:
//   main_server --model <gguf> [--host 127.0.0.1] [--port 8008]
//   No built-in authentication; bind to a trusted interface or use a proxy.
// 响应头: x-typesafe-request-id(回显或生成), server-timing.
#include "httplib.h"
#include "kev_api.h"
#include "kev_model.h"
#include "kev_server_backend.h"
#include "kev_gguf_arch.h"
// NOTE: llama-free host. Log filtering that used to live here (llama_log_set)
// is now installed inside the backend dll (the only module linking llama).

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <charconv>
#include <filesystem>
#include <system_error>
#include <string>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

using nlohmann::json;

// 每个请求一行核心日志
static void log_req(const char * method, const char * path, int status, double ms,
                    int in_tok, int out_tok) {
    std::time_t now = std::time(nullptr);
    std::tm tmv; 
#if defined(_WIN32)
    localtime_s(&tmv, &now);
#else
    localtime_r(&now, &tmv);
#endif
    char ts[32];
    std::strftime(ts, sizeof ts, "%H:%M:%S", &tmv);
    std::fprintf(stderr, "[%s] %s %s %d %.0fms input=%d output=%d\n",
                 ts, method, path, status, ms, in_tok, out_tok);
}

static std::string request_id(const httplib::Request & req) {
    if (req.has_header("x-typesafe-request-id")) return req.get_header_value("x-typesafe-request-id");
    // generate an id (not cryptographically strong; enough for a request tag)
    std::time_t now = std::time(nullptr);
    static long c = 0;
    char b[64];
    std::snprintf(b, sizeof b, "%08lx%08lx%04lx", (unsigned long) now, (unsigned long)(now >> 32),
                  (unsigned long)(++c));
    return b;
}

static json model_card(const kev::KevModel & m, const std::string & base) {
    json card;
    card["description"] = "kevcpp logits-primary decision model on " + base + " (model-agnostic logits discriminant, no KEV/head/LoRA-fold)";
    card["release_date"] = "unknown";
    card["run"] = "kevcpp";
    card["base"] = base;
    card["backend"] = "llama.cpp";
    card["backend_name"] = m.backend_name();
    card["backend_device"] = m.backend_device();
    card["backend_version"] = m.backend_version();
    card["dtype"] = "fp32";
    card["temperature"] = 1.0;
    const auto cache = m.prefix_cache_snapshot();
    card["prefix_cache"] = {{"size", cache.capacity}, {"cached_prefixes", cache.cached_prefixes},
                            {"lookups", cache.lookups}, {"hits", cache.hits},
                            {"misses", cache.misses}, {"evictions", cache.evictions}};
    return card;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--kev-internal-probe") == 0) {
        const std::string name = argv[2];
        if (name != "cuda" && name != "vulkan" && name != "sensenova-cuda" && name != "sensenova-vulkan") return 12;
        return 10 + kev::backend_probe_child(name);
    }
    std::string model_path, host = "127.0.0.1";
    std::string backend;
    bool backend_set = false;
    int port = 8008, threads = 0, ctx = -1, max_concurrency = 8, prefix_capacity = 4;
    int n_batch = 0, n_ubatch = 0;   // 0 = use backend defaults (512/256)
    uint64_t kv_budget_bytes = 0;
    bool kv_budget_set = false;
    bool quiet = false;
    bool prefix_reuse = true;
    // MoE 专家 offload / GPU 层数控制。--gpu-layers N: offload 到 GPU 的层数(负=全上设备,
    // 0=全 CPU); --moe-mode vram|ram: vram=专家全量进显存(跟随 --gpu-layers), ram=专家强制
    // 留系统内存、按需转显存(降低显存占用, 默认节省显存)。仅对 MoE 模型 + 非 cpu 后端有意义。
    int gpu_layers = 0;
    bool gpu_layers_set = false;    // 是否显式指定 --gpu-layers
    std::string moe_mode = "ram";   // 默认省显存: 专家留内存, 其余按 --gpu-layers
    bool moe_mode_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") model_path = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--threads" || a == "-t") threads = std::atoi(next().c_str());
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--max-concurrency") max_concurrency = std::atoi(next().c_str());
        else if (a == "--prefix-capacity") prefix_capacity = std::atoi(next().c_str());
        else if (a == "--no-prefix-reuse") prefix_reuse = false;
        else if (a == "--kv-budget-bytes") {
            const std::string value = next();
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kv_budget_bytes);
            if (value.empty() || parsed.ec != std::errc() || parsed.ptr != value.data() + value.size() || !kv_budget_bytes) {
                std::fprintf(stderr, "--kv-budget-bytes requires a positive integer\n");
                return 2;
            }
            kv_budget_set = true;
        }
        else if (a == "--n-batch") n_batch = std::atoi(next().c_str());
        else if (a == "--n-ubatch") n_ubatch = std::atoi(next().c_str());
        else if (a == "--backend") { backend = next(); backend_set = true; }
        else if (a == "--gpu-layers") {
            const std::string value = next();
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), gpu_layers);
            if (value.empty() || parsed.ec != std::errc() || parsed.ptr != value.data() + value.size()) {
                std::fprintf(stderr, "--gpu-layers requires an integer\n");
                return 2;
            }
            gpu_layers_set = true;
        }
        else if (a == "--moe-mode") { moe_mode = next(); moe_mode_set = true; }
        else if (a == "--quiet") quiet = true;
        else if (a == "--help" || a == "-h") {
            std::fprintf(stderr,
              "usage: main_server --model gguf [options]\n"
              "  --host ip  --port p listen address/port (default 127.0.0.1:8008)\n"
              "  --threads N / -t N  compute threads (0 or unset = auto detect cores, cap 32)\n"
               "  --ctx N             requested total context (default 8192); llama alignment may change it\n"
               "  --max-concurrency N concurrent sequence slots (default 8; lower values increase per-sequence context)\n"
                "  --prefix-capacity N prefix cache slots (default 4)\n"
                "  --no-prefix-reuse   disable global prefix reuse (for A/B testing)\n"
               "  --kv-budget-bytes N context buffer budget in bytes (default: model file size / 4,\n"
               "                       derived by the backend from the complete split-aware GGUF set);\n"
               "                       selects up to the llama-aligned --ctx capacity\n"
               "                       SenseNova models default to no budget; an explicit budget\n"
               "                       checks the fixed context after allocation, without resizing it\n"
              "  --n-batch N         llama n_batch (single llama_decode logical max, default 512)\n"
              "  --n-ubatch N        llama n_ubatch (actual prefill block, default 256; must be <= n_batch)\n"
              "  --backend <name>    CLI overrides KEV_BACKEND; otherwise default is auto.\n"
              "                       cpu, vulkan, cuda, gpu, or ik; model adaptation is automatic.\n"
              "  --gpu-layers N      layers offloaded to GPU (neg=all, 0=none; default: neg for gpu backends).\n"
               "  --moe-mode <mode>   MoE expert placement: 'ram' (default, experts stay in host RAM to save\n"
               "                       VRAM, loaded on demand) or 'vram' (experts fully in VRAM). MoE only.\n"
               "                       SenseNova models support only 'vram' (their default).\n"
              "  --quiet             suppress per-request log lines\n");
            return 0;
        }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: main_server --model model.gguf [options]\n");
        return 2;
    }
    std::string backend_err;
    if (!kev::resolve_server_backend(backend_set, backend, std::getenv("KEV_BACKEND"), backend, &backend_err)) {
        std::fprintf(stderr, "kevcpp error: %s\n", backend_err.c_str());
        return 2;
    }
    if (moe_mode != "ram" && moe_mode != "vram") {
        std::fprintf(stderr, "--moe-mode must be 'ram' or 'vram'\n");
        return 2;
    }
    if ((backend == "cpu" || backend == "ik" || backend == "sensenova-cpu") && gpu_layers_set && gpu_layers != 0) {
        std::fprintf(stderr, "--gpu-layers must be 0 for CPU backends\n");
        return 2;
    }
    if (backend == "auto") {
        std::string arch;
        if (!kev::read_gguf_arch(model_path, arch, &backend_err)) {
            std::fprintf(stderr, "kevcpp error: cannot read model architecture: %s\n", backend_err.c_str());
            return 1;
        }
        if (!kev::select_automatic_backend(argv[0], arch, gpu_layers_set, gpu_layers, backend, backend_err)) {
            std::fprintf(stderr, "kevcpp error: %s\n", backend_err.c_str());
            return 1;
        }
        std::fprintf(stderr, "kevcpp auto selected %s for architecture %s\n", backend.c_str(), arch.c_str());
    }
    if (backend != "cpu" && backend != "ik" && backend != "sensenova-cpu" && gpu_layers_set && gpu_layers == 0) {
        std::fprintf(stderr, "--gpu-layers 0 requires a CPU backend\n");
        return 2;
    }
    if (!kev::protect_cpu_backend(backend)) {
        std::fprintf(stderr, "kevcpp error: cannot disable GPU backend registration\n");
        return 1;
    }

    // (llama.cpp log filtering is installed inside the backend dll at init; the
    //  host is llama-free and cannot call llama_log_set.)

    if (!quiet) std::fprintf(stderr, "kevcpp server loading model: %s\n", model_path.c_str());
    kev::KevModelOptions opt;
    opt.model_path = model_path;
    opt.n_ctx = ctx > 0 ? ctx : 8192; opt.n_threads = threads; opt.backend = backend;
    opt.max_concurrency = max_concurrency > 0 ? max_concurrency : 1;
    opt.prefix_capacity = prefix_capacity > 0 ? prefix_capacity : 1;
    opt.n_batch = n_batch; opt.n_ubatch = n_ubatch;
    // Match the established scoring path without exposing runtime switches.
    opt.allow_selected_logits = true;
    opt.enable_batching = false;
    if (kv_budget_set) {
        std::fprintf(stderr, "kevcpp context memory budget: %llu bytes (specified)\n",
                     static_cast<unsigned long long>(kv_budget_bytes));
        opt.kv_budget_bytes = kv_budget_bytes;
    } else {
        // Backend derives the default from the loaded model's complete
        // (split-aware) GGUF file set; the host stays llama-free and must not
        // guess from a single file's size.
        opt.kv_budget_auto = true;
        opt.kv_budget_auto_default = true;
    }
    opt.enable_global_prefix_reuse = prefix_reuse;
    // MoE 专家 offload / GPU 层数:
    //  - 后端为 CPU 时 n_gpu_layers 恒 0(全 CPU, legacy 行为; MoE offload 无意义)。
    //  - 后端为 GPU/Vulkan 时, 未显式给 --gpu-layers 则默认全层上设备(n_gpu_layers=-1);
    //    显式给了则用给定值。
    //  - --moe-mode ram  => moe_offload=1, 专家经 tensor_buft_overrides 强制留 host RAM;
    //    --moe-mode vram => moe_offload=0, 专家跟随 n_gpu_layers 全量进显存。
    if (backend == "cpu" || backend == "ik" || backend == "sensenova-cpu") {
        opt.n_gpu_layers = 0;
    } else {
        opt.n_gpu_layers = gpu_layers_set ? gpu_layers : -1;
    }
    opt.moe_offload  = (moe_mode == "ram") ? 1 : 0;
    opt.moe_offload_default = !moe_mode_set;
    kev::KevModel model;
    std::string err;
    if (!model.init(opt, &err)) { std::fprintf(stderr, "kevcpp error: init failed: %s\n", err.c_str()); return 1; }
    if (!quiet) {
        std::fprintf(stderr, "kevcpp server model ready (n_embd=%d "
                     "logits_channel=%s)\n",
                 model.n_embd(),
                 model.logits_channel_active() ? "ON" : "OFF");
        std::fprintf(stderr, "kevcpp using backend '%s' (device=%s, ver=%s)\n",
                 model.backend_name(), model.backend_device(), model.backend_version());
        std::fprintf(stderr, "kevcpp using %d threads %s (n_threads_batch=%d)\n",
                 model.threads_actual(), threads == 0 ? "(auto)" : "(set)", model.threads_batch_actual());
        std::fprintf(stderr, "kevcpp batch config: n_batch=%d n_ubatch=%d\n",
                 n_batch > 0 ? n_batch : 512, n_ubatch > 0 ? n_ubatch : 256);
    }

    httplib::Server svr;
    svr.set_payload_max_length(16ull * 1024 * 1024);

    svr.Post("/v1/systemone", [&](const httplib::Request & req, httplib::Response & res) {
        auto t0 = std::chrono::steady_clock::now();
        res.set_header("x-typesafe-request-id", request_id(req));
        auto elapsed_ms = [&]() {
            return (double) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count() / 1e3;
        };
        std::string err;
        nlohmann::ordered_json body;
        try { body = nlohmann::ordered_json::parse(req.body); }
        catch (...) { res.status = 400; res.set_content(R"({"detail":"invalid JSON body"})", "application/json");
                      if (!quiet) log_req("POST", "/v1/systemone", 400, elapsed_ms(), 0, 0); return; }
        double model_ms = 0.0;
        json out = kev::systemone_json(model, body, &model_ms, &err);
        if (out.is_null()) {
            res.status = 422;
            json e = {{"detail", err.empty() ? std::string("could not answer request") : err}};
            res.set_content(e.dump(), "application/json");
            if (!quiet) log_req("POST", "/v1/systemone", 422, elapsed_ms(), 0, 0);
            return;
        }
        res.set_content(out.dump(), "application/json");
        char tb[64];
        std::snprintf(tb, sizeof tb, "app;dur=%.1f", elapsed_ms());
        res.set_header("server-timing", tb);
        int in_tok = 0, out_tok = 0;
        if (out.contains("usage")) {
            in_tok  = out["usage"].value("input_tokens", 0);
            out_tok = out["usage"].value("output_tokens", 0);
        }
        if (!quiet) log_req("POST", "/v1/systemone", 200, elapsed_ms(), in_tok, out_tok);
    });

    svr.Get("/v1/models", [&](const httplib::Request & req, httplib::Response & res) {
        auto t0 = std::chrono::steady_clock::now();
        res.set_header("x-typesafe-request-id", request_id(req));
        auto elapsed_ms = [&]() {
            return (double) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count() / 1e3;
        };
        auto card = [&](const std::string & name) {
            json c;
            c["name"] = name;
            c["description"] = "kevcpp logits-primary decision model (model-agnostic logits discriminant)";
            c["release_date"] = "unknown";
            c["base"] = model_path;
            c["backend"] = "llama.cpp";
            c["backend_name"] = model.backend_name();
            c["backend_device"] = model.backend_device();
            c["backend_version"] = model.backend_version();
            c["dtype"] = "fp32";
            c["temperature"] = 1.0;
             const auto cache = model.prefix_cache_snapshot();
             c["prefix_cache"] = {{"size", cache.capacity}, {"cached_prefixes", cache.cached_prefixes},
                                  {"lookups", cache.lookups}, {"hits", cache.hits},
                                  {"misses", cache.misses}, {"evictions", cache.evictions}};
            return c;
        };
        json out = {{"models", json::array({card("kev-latest"), card("jev-latest")})}};
        res.set_content(out.dump(), "application/json");
        char tb[64]; std::snprintf(tb, sizeof tb, "app;dur=%.1f", elapsed_ms());
        res.set_header("server-timing", tb);
        if (!quiet) log_req("GET", "/v1/models", 200, elapsed_ms(), 0, 0);
    });

    std::fprintf(stderr, "kevcpp server listening on %s:%d  (POST /v1/systemone, GET /v1/models; no auth)\n",
                 host.c_str(), port);
    svr.listen(host.c_str(), port);
    model.close();
    return 0;
}
