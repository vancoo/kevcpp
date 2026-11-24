#pragma once

#include "kev_backend.h"
#include "llama.h"
#ifdef KEV_BITNET_CPU
#include "llama-ext.h"
#else
#include "../third_party/llama.cpp/src/llama-ext.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>

namespace kev_backend_kv_budget {

inline uint64_t budget(const kev_backend_params * p) {
    return p->struct_size >= offsetof(kev_backend_params, kv_budget_bytes) + sizeof(p->kv_budget_bytes)
        ? p->kv_budget_bytes : 0;
}

// create(cparams) must assign ctx and may adjust other context parameters.
template <typename Create>
bool init(llama_context *& ctx, llama_context_params & params, uint64_t limit,
          Create create, std::string & error) {
    if (!limit) {
        create(params);
        if (!ctx) error = "failed to init context";
        return ctx != nullptr;
    }

    const uint32_t original = params.n_ctx;
    const uint32_t n_seq_max = params.n_seq_max ? params.n_seq_max : 1;
    const bool kv_unified = params.kv_unified;
    const uint64_t max32 = std::numeric_limits<uint32_t>::max();
    // Mirror llama-context.cpp: pad the total, divide, then pad each sequence.
    // Check each intermediate before llama's uint32_t GGML_PAD can wrap.
    if (!original || uint64_t(original) + 255 > max32) {
        error = "invalid or overflowing context size for budget search: n_ctx=" + std::to_string(original);
        return false;
    }
    const uint64_t padded = (uint64_t(original) + 255) & ~uint64_t(255);
    const uint64_t divided = kv_unified ? padded : padded / n_seq_max;
    if (!divided || divided + 255 > max32) {
        error = "invalid or overflowing per-sequence context size for budget search";
        return false;
    }
    const uint64_t per_seq = (divided + 255) & ~uint64_t(255);
    const uint64_t upper64 = per_seq * (kv_unified ? 1 : uint64_t(n_seq_max));
    const uint64_t step64 = uint64_t(256) * (kv_unified ? 1 : uint64_t(n_seq_max));
    if (upper64 > max32 || step64 > max32) {
        error = "aligned context size overflows uint32_t for budget search";
        return false;
    }
    const uint32_t upper = static_cast<uint32_t>(upper64);
    const uint32_t step = static_cast<uint32_t>(step64);
    const uint32_t max_units = upper / step;
    const uint32_t original_n_seq_max = params.n_seq_max;
#ifndef KEV_BITNET_CPU
    bool have_head = false;
    bool lm_head = false;
    unsigned head_changes = 0;
#endif

    // A selected-head creation can permanently fall back to the normal head.
    // Measurements from different head configurations must not share bounds.
    for (;;) {
        uint32_t low = 0;
        uint32_t high = max_units;
        uint64_t minimum_bytes = 0;
        bool restart = false;

        auto check = [&](uint32_t units, bool final, uint64_t & bytes) -> bool {
            const uint32_t expected = units * step;
            // Preserve llama's pre-alignment n_batch calculation at the upper bound.
            const uint32_t requested = units == max_units ? original : expected;
            params.n_ctx = requested;
            create(params);
            if (!ctx) {
                error = std::string(final ? "failed to recreate" : "failed to initialize") +
                        " context for budget check: n_ctx=" + std::to_string(requested) +
                        "; initialization failure is not evidence of budget overflow";
                return false;
            }
            if (params.n_seq_max != original_n_seq_max || params.kv_unified != kv_unified || params.n_ctx != requested) {
                error = "context creation changed budget search parameters for n_ctx=" + std::to_string(requested);
                llama_free(ctx); ctx = nullptr;
                return false;
            }
#ifndef KEV_BITNET_CPU
            if (have_head && params.lm_head != lm_head) {
                if (++head_changes > 1) {
                    error = "context head configuration changed repeatedly during budget search";
                    llama_free(ctx); ctx = nullptr;
                    return false;
                }
                restart = true;
            }
            have_head = true;
            lm_head = params.lm_head;
            if (restart) {
                llama_free(ctx); ctx = nullptr;
                return true;
            }
#endif

            bytes = 0;
            try {
                for (const auto & item : llama_get_memory_breakdown(ctx)) {
                    const auto size = item.second.context;
                    if (size > std::numeric_limits<uint64_t>::max() - bytes) {
                        llama_free(ctx); ctx = nullptr;
                        error = "context memory breakdown overflow";
                        return false;
                    }
                    bytes += static_cast<uint64_t>(size);
                }
            } catch (const std::exception & e) {
                llama_free(ctx); ctx = nullptr;
                error = std::string("failed to inspect context memory: ") + e.what();
                return false;
            } catch (...) {
                llama_free(ctx); ctx = nullptr;
                error = "failed to inspect context memory";
                return false;
            }
            const uint32_t actual = llama_n_ctx(ctx);
            const uint32_t per_seq = llama_n_ctx_seq(ctx);
            const uint32_t expected_per_seq = kv_unified ? expected : expected / n_seq_max;
            if (actual > upper || actual != expected || per_seq != expected_per_seq || per_seq % 256 != 0) {
                error = "context does not satisfy budget search bounds or alignment: requested=" +
                        std::to_string(requested) + ", upper=" + std::to_string(upper) +
                        ", n_ctx=" + std::to_string(actual) + ", n_ctx_seq=" + std::to_string(per_seq);
                llama_free(ctx); ctx = nullptr;
                return false;
            }
            return true;
        };

        // Assume context buffer usage is monotonic in aligned context units.
        while (low < high) {
            const uint32_t units = low + (high - low + 1) / 2;
            uint64_t bytes = 0;
            if (!check(units, false, bytes)) return false;
            if (restart) break;
            llama_free(ctx); ctx = nullptr;
            if (bytes <= limit) {
                low = units;
            } else {
                if (units == 1) minimum_bytes = bytes;
                high = units - 1;
            }
        }
        if (restart) continue;
        if (!low) {
            error = "minimum context exceeds budget: bytes=" + std::to_string(minimum_bytes) +
                    ", budget=" + std::to_string(limit) + ", n_ctx=" + std::to_string(step);
            return false;
        }

        uint64_t bytes = 0;
        if (!check(low, true, bytes)) return false;
        if (restart) continue;
        if (bytes > limit) {
            error = "recreated context exceeds budget: bytes=" + std::to_string(bytes) +
                    ", budget=" + std::to_string(limit) + ", n_ctx=" + std::to_string(low * step);
            llama_free(ctx); ctx = nullptr;
            return false;
        }
        std::fprintf(stderr, "[kev] context memory buffers: %llu bytes (budget %llu), requested n_ctx=%u, aligned upper n_ctx=%u, selected n_ctx=%u, n_ctx_seq=%u\n",
                     static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(limit),
                     original, upper, llama_n_ctx(ctx), llama_n_ctx_seq(ctx));
        return true;
    }
}

} // namespace kev_backend_kv_budget
