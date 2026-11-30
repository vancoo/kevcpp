#include "../src/kev_api.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct kev_backend {
    std::map<int, std::vector<int32_t>> seqs;
    std::vector<int32_t> output;
};

static kev_backend * active = nullptr;
static bool fail_prefix = false;
static bool fail_output = false;
static int copied = 0;
static int multi_calls = 0;
static int probe_merges = 0;
static bool fail_copy = false;
static bool fail_clear = false;
static bool copy_capable = true;
static int copy_attempts = 0;
static int last_output_start = -1;
static void check(bool ok, const char * message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}
static int init(kev_backend_t *, const kev_backend_params *, char *, size_t) { return 0; }
static void destroy(kev_backend_t * b) { delete b; active = nullptr; }
static int clear_seq(kev_backend_t * b, int32_t seq) {
    if (fail_clear && seq >= 2) { fail_clear = false; return 1; }
    b->seqs.erase(seq); return 0;
}
static int copy_seq(kev_backend_t * b, int32_t src, int32_t dst) {
    ++copy_attempts;
    if (!copy_capable) return 1;
    if (fail_copy) { fail_copy = false; return 1; }
    if (!b->seqs.count(src) || b->seqs.count(dst)) return 1;
    b->seqs[dst] = b->seqs[src]; ++copied; return 0;
}
static int decode(kev_backend_t * b, const kev_backend_decode_seq * d, char *, size_t) {
    auto & s = b->seqs[d->seq];
    if ((int) s.size() != d->start_pos || d->n_tokens <= 0) return 1;
    if (fail_prefix && d->seq >= 2) { fail_prefix = false; return 1; }
    if (fail_output && d->n_logits_pos) { fail_output = false; return 1; }
    s.insert(s.end(), d->tokens, d->tokens + d->n_tokens);
    if (d->n_logits_pos) {
        b->output = s;
        last_output_start = d->start_pos;
    }
    return 0;
}
static int logits(kev_backend_t * b, int32_t, int32_t token, float * out) {
    unsigned hash = 0;
    for (int32_t t : b->output) hash = hash * 31u + (unsigned) t;
    *out = (float) ((hash ^ ((unsigned) token * 101u)) % 101u) / 20.0f;
    return 0;
}
static int multi_decode(kev_backend_t *, const int32_t *, const int32_t *, const int32_t *,
                        const int32_t *, int32_t, const int32_t *, const int32_t *,
                        int32_t, int32_t *, int32_t, char *, size_t) {
    ++multi_calls;
    return 1;
}
static int32_t tokenize(kev_backend_t *, const char * text, int32_t n, bool, bool,
                        int32_t * out, int32_t cap, char *, size_t) {
    const std::string s(text, (size_t) n);
    if (s == "yes" || s == "no") { out[0] = s == "yes" ? 300 : 301; return 1; }
    std::vector<int32_t> ids;
    for (int32_t i = 0; i < n; ++i) {
        // A synthetic cross-boundary BPE merge tests why probe token counts
        // cannot be used without a token-by-token LCP.
        if (i + 1 < n && text[i] == 'X' && text[i + 1] == '\n') {
            if (s.find("[user]Context:") != std::string::npos) ++probe_merges;
            ids.push_back(400); ++i;
        } else ids.push_back((unsigned char) text[i]);
    }
    if ((int) ids.size() > cap) return -(int32_t) ids.size();
    std::copy(ids.begin(), ids.end(), out);
    return (int32_t) ids.size();
}
static int chat_data(kev_backend_t *, int kind, char * out, size_t cap, size_t * needed, char *, size_t) {
    const std::string value = kind == KEV_BACKEND_CHAT_TEMPLATE
        ? "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
          "{% if enable_thinking %}THINK{% else %}NOTHINK{% endif %}"
          "{% if add_generation_prompt %}[assistant]{% endif %}"
        : "";
    *needed = value.size() + 1;
    if (!out || cap < *needed) return 2;
    std::memcpy(out, value.c_str(), *needed);
    return 0;
}

extern "C" kev_backend_meta kev_backend_get_meta() {
    return {KEV_BACKEND_ABI_VERSION, "fake", "cpu", "test", copy_capable ? KEV_BACKEND_CAP_SEQ_MEMORY : 0u, sizeof(kev_backend_meta)};
}
extern "C" kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{};
    ops.struct_size = sizeof(ops);
    ops.init = init; ops.destroy = destroy; ops.decode_seq = decode;
    ops.seq_clear = clear_seq; ops.seq_copy = copy_seq; ops.read_logits = logits;
    ops.vocab_n_tokens = [](kev_backend_t *) -> int32_t { return 1000; };
    ops.n_ctx_seq_capacity = [](kev_backend_t *) -> int32_t { return 4096; };
    ops.n_batch = [](kev_backend_t *) -> int32_t { return 64; };
    ops.decode_multi_seq = multi_decode;
    ops.tokenize = tokenize;
    return ops;
}
extern "C" kev_backend_t * kev_backend_create() { active = new kev_backend; return active; }
extern "C" void kev_backend_destroy(kev_backend_t * b) { destroy(b); }
extern "C" int kev_backend_get_chat_data(kev_backend_t * b, int k, char * o, size_t c,
                                         size_t * n, char * e, size_t ec) {
    return chat_data(b, k, o, c, n, e, ec);
}

static nlohmann::ordered_json request(const std::string & state) {
    using json = nlohmann::ordered_json;
    auto body = json::parse(R"({"state":"placeholder","questions":{"a":{"type":"choice","instructions":"pick","criteria":{"x":"one","y":"two"}},"b":{"type":"score","instructions":"rank","criteria":["low","high"]},"c":{"type":"noul","instructions":"is it?"},"d":{"type":"noul","instructions":"judge","criteria":{"true":"yes","false":"no"}}}})");
    body["state"] = state;
    return body;
}

static nlohmann::json run(kev::KevModel & model, const nlohmann::ordered_json & body) {
    std::string error;
    auto result = kev::systemone_json(model, body, nullptr, &error);
    if (result.is_null()) { std::cerr << error << '\n'; std::exit(1); }
    return result;
}

int main() {
    const auto model_path = std::filesystem::current_path() /
        ("kev_model_prefix_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    {
        std::ofstream file(model_path, std::ios::binary | std::ios::trunc);
        const unsigned char metadata[] = {
            'G','G','U','F', 3,0,0,0, 0,0,0,0,0,0,0,0, 1,0,0,0,0,0,0,0,
            20,0,0,0,0,0,0,0, 'g','e','n','e','r','a','l','.','a','r','c','h','i','t','e','c','t','u','r','e',
            8,0,0,0, 5,0,0,0,0,0,0,0, 'l','l','a','m','a'
        };
        file.write(reinterpret_cast<const char *>(metadata), sizeof(metadata));
        check(bool(file), "write GGUF fixture");
    }
    auto body = request("private context X");
    nlohmann::json baseline;
    {
        kev::KevModel model;
        kev::KevModelOptions opt; opt.model_path = model_path.string(); opt.enable_batching = false; opt.decision.cache_prefix = false;
        std::string error;
        check(model.init(opt, &error), "baseline init");
        baseline = run(model, body);
        check(model.prefix_cache_snapshot().hits == 0, "disabled cache");
    }
    {
        copy_capable = false;
        copy_attempts = 0;
        kev::KevModel model;
        kev::KevModelOptions opt; opt.model_path = model_path.string(); opt.prefix_capacity = 2;
        std::string error;
        check(model.init(opt, &error), "no-copy init");
        auto first = run(model, body);
        auto second = run(model, body);
        check(first["answers"] == baseline["answers"] && second["answers"] == baseline["answers"], "no-copy scoring parity");
        auto snapshot = model.prefix_cache_snapshot();
        check(copy_attempts == 0 && snapshot.cached_prefixes == 0 && snapshot.lookups == 0, "no-copy avoids checkpoints");
        check(active->seqs.empty(), "no-copy scratch cleanup");
        fail_output = true;
        check(kev::systemone_json(model, body, nullptr, &error).is_null(), "no-copy failure surfaced");
        check(active->seqs.empty() && run(model, body)["answers"] == baseline["answers"], "no-copy failure recovery");
        copy_capable = true;
    }
    {
        kev::KevModel model;
        kev::KevModelOptions opt; opt.model_path = model_path.string(); opt.enable_batching = true; opt.prefix_capacity = 2;
        std::string error;
        check(model.init(opt, &error), "cache init");
        auto first = run(model, body);
        check(first["answers"] == baseline["answers"] && first["usage"] == baseline["usage"], "cold parity");
        auto s1 = model.prefix_cache_snapshot();
        check(s1.cached_prefixes > 0 && s1.lookups > 0, "cross-question checkpoints");
        auto second = run(model, body);
        auto s2 = model.prefix_cache_snapshot();
        check(second["answers"] == baseline["answers"] && s2.lookups > s1.lookups, "cross-request parity and lookups");
        check(copied > 0 && multi_calls == 0 && active->seqs.count(0) == 0 && active->seqs.count(1) == 0,
              "serial copy and scratch cleanup");

        std::atomic<bool> stop{false};
        std::thread reader([&] { while (!stop) (void) model.prefix_cache_snapshot(); });
        for (int i = 0; i < 5; ++i) (void) run(model, body);
        stop = true;
        reader.join();

        fail_output = true;
        auto fresh = request("different private state Z");
        std::string failure;
        check(kev::systemone_json(model, fresh, nullptr, &failure).is_null(), "injected output failure");
        check(!failure.empty(), "failure surfaced");
        auto after_failure = model.prefix_cache_snapshot();
        check(after_failure.cached_prefixes < 2, "failed request did not publish checkpoint");
        fail_prefix = true;
        (void) run(model, fresh);
        check(model.prefix_cache_snapshot().cached_prefixes <= 2, "prefill failure fallback");
    }
    {
        kev::KevModel model;
        kev::KevModelOptions opt; opt.model_path = model_path.string(); opt.prefix_capacity = 2;
        std::string error;
        check(model.init(opt, &error), "direct init");
        kev::KevRequest req;
        req.binary_context = "Context:\nshared X";
        kev::KevQuestion q;
        q.letter_choice = true; q.keys = {"one", "two"};
        q.binary_messages = {req.binary_context + "\nChoice:\nA: one\nB: two\nQuestion:\nselect"};
        req.questions.push_back(q);
        auto first = model.probs(req, &error);
        check(!first.probs.empty() && probe_merges > 0 && last_output_start > 0, "BPE checkpoint populated");
        const auto before = model.prefix_cache().contents();
        check(before.size() == 1, "single direct checkpoint");
        const auto full_prompt = active->output;
        const auto & captured_prefix = before[0].second;
        check(captured_prefix.size() < full_prompt.size() &&
              std::equal(captured_prefix.begin(), captured_prefix.end(), full_prompt.begin()), "exact checkpoint");
        auto repeated = model.probs(req, &error);
        check(repeated.probs == first.probs && model.prefix_cache_snapshot().hits == 1, "direct cross-request hit and parity");
        req.questions[0].binary_messages[0] += " longer";
        auto second = model.probs(req, &error);
        check(!second.probs.empty() && model.prefix_cache_snapshot().hits == 2, "direct cross-question hit");
    }
    {
        kev::KevModel model;
        kev::KevModelOptions opt; opt.model_path = model_path.string(); opt.prefix_capacity = 1;
        std::string error;
        check(model.init(opt, &error), "copy failure init");
        fail_copy = true;
        check(kev::systemone_json(model, body, nullptr, &error).is_null(), "copy failure surfaced");
        check(model.prefix_cache_snapshot().cached_prefixes == 0, "copy failure unpublished");
        error.clear();
        fail_clear = true;
        (void) run(model, body);
        check(model.prefix_cache_snapshot().cached_prefixes <= 1, "clear failure fallback");
    }
    std::filesystem::remove(model_path);
    std::cout << "model prefix cache tests passed\n";
}
