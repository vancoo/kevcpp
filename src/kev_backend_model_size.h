#pragma once

#include "kev_backend.h"
#include "llama.h"
#include "gguf.h"

#include <charconv>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace kev_backend_model_size {

struct split_metadata {
    bool has_count = false;
    uint16_t count = 0;
    bool has_index = false;
    uint16_t index = 0;
};

inline bool read_split_metadata(const char * path, split_metadata & out, std::string & error) {
    out = {};
    const gguf_init_params params{true, nullptr};
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(gguf_init_from_file(path, params), gguf_free);
    if (!ctx) {
        error = "cannot read GGUF metadata: " + std::string(path);
        return false;
    }
    auto read = [&](const char * key, bool & present, uint16_t & value) {
        const int64_t id = gguf_find_key(ctx.get(), key);
        if (id < 0) return true;
        if (gguf_get_kv_type(ctx.get(), id) != GGUF_TYPE_UINT16) {
            error = "invalid GGUF metadata type for " + std::string(key) + ": " + path;
            return false;
        }
        present = true;
        value = gguf_get_val_u16(ctx.get(), id);
        return true;
    };
    return read("split.count", out.has_count, out.count) &&
           read("split.no", out.has_index, out.index);
}

inline bool loaded_split_metadata(const llama_model * model, split_metadata & out, std::string & error) {
    out = {};
    if (!model) {
        error = "model must be loaded before calculating the default budget";
        return false;
    }
    auto read = [&](const char * key, bool & present, uint16_t & value) {
        char buf[32] = {};
        const int32_t length = llama_model_meta_val_str(model, key, buf, sizeof(buf));
        if (length == -1) return true;
        if (length <= 0 || static_cast<size_t>(length) >= sizeof(buf)) {
            error = "invalid loaded model metadata: " + std::string(key);
            return false;
        }
        unsigned parsed = 0;
        const auto result = std::from_chars(buf, buf + length, parsed);
        if (result.ec != std::errc() || result.ptr != buf + length || parsed > UINT16_MAX) {
            error = "invalid loaded model metadata: " + std::string(key);
            return false;
        }
        present = true;
        value = static_cast<uint16_t>(parsed);
        return true;
    };
    return read("split.count", out.has_count, out.count) &&
           read("split.no", out.has_index, out.index);
}

// The path must be the one passed to llama_model_load_from_file, not a custom
// llama_model_load_from_splits list. Never infer a split from its name alone.
inline bool file_bytes(const char * path, const split_metadata & loaded, uint64_t & bytes, std::string & error) {
    bytes = 0;
    error.clear();
    if (!path || !*path) {
        error = "model path required for default budget";
        return false;
    }
    try {
        split_metadata first;
        if (!read_split_metadata(path, first, error)) return false;
        if (first.has_count != loaded.has_count || first.has_index != loaded.has_index ||
            (first.has_count && first.count != loaded.count) ||
            (first.has_index && first.index != loaded.index)) {
            error = "loaded model and GGUF split metadata differ";
            return false;
        }
        if ((first.has_count && first.count == 0) ||
            (!first.has_count && first.has_index) ||
            (first.has_index && first.index != 0) ||
            (first.has_count && first.count > 1 && !first.has_index)) {
            error = "invalid first GGUF split metadata";
            return false;
        }
        const uint32_t count = first.has_count ? first.count : 1;
        std::vector<std::string> paths;
        paths.reserve(count);
        paths.emplace_back(path);
        if (count > 1) {
            const std::string input(path);
            std::vector<char> buffer(input.size() + 64, '\0');
            const int32_t length = llama_split_prefix(buffer.data(), buffer.size(), path, 0, count);
            if (length <= 0 || static_cast<size_t>(length) >= buffer.size()) {
                error = "invalid first GGUF split path: " + input;
                return false;
            }
            const std::string prefix(buffer.data(), static_cast<size_t>(length));
            for (uint32_t i = 1; i < count; ++i) {
                const int32_t size = llama_split_path(buffer.data(), buffer.size(), prefix.c_str(), i, count);
                if (size <= 0 || static_cast<size_t>(size) >= buffer.size()) {
                    error = "cannot construct GGUF split path";
                    return false;
                }
                paths.emplace_back(buffer.data(), static_cast<size_t>(size));
                split_metadata part;
                if (!read_split_metadata(paths.back().c_str(), part, error)) return false;
                if (!part.has_index || part.index != i || (part.has_count && part.count != count)) {
                    error = "invalid GGUF split metadata: " + paths.back();
                    return false;
                }
            }
        }
        uint64_t total = 0;
        for (const auto & item : paths) {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(item, ec) || ec) {
                error = "cannot inspect model file: " + item;
                return false;
            }
            const auto size = std::filesystem::file_size(item, ec);
            if (ec || size == 0 || size > std::numeric_limits<uint64_t>::max() - total) {
                error = "invalid or overflowing model file size: " + item;
                return false;
            }
            total += static_cast<uint64_t>(size);
        }
        if (total < 4) {
            error = "model files too small for default budget";
            return false;
        }
        bytes = total;
        return true;
    } catch (const std::exception & e) {
        error = std::string("cannot determine model size: ") + e.what();
        return false;
    } catch (...) {
        error = "cannot determine model size";
        return false;
    }
}

inline bool default_budget(const llama_model * model, const char * path, uint64_t & budget, std::string & error) {
    budget = 0;
    try {
        split_metadata metadata;
        uint64_t bytes = 0;
        if (!loaded_split_metadata(model, metadata, error) || !file_bytes(path, metadata, bytes, error)) return false;
        budget = bytes / 4;
        return true;
    } catch (const std::exception & e) {
        error = std::string("cannot determine default budget: ") + e.what();
        return false;
    } catch (...) {
        error = "cannot determine default budget";
        return false;
    }
}

// Resolve the effective budget limit for a backend init: explicit
// kv_budget_bytes wins; kv_budget_auto derives it from the loaded model's
// complete split-aware GGUF file set. Fails closed on unreadable metadata.
inline bool resolve_budget(const llama_model * model, const char * path,
                           const kev_backend_params * p, uint64_t & out, std::string & error) {
    out = 0;
    const uint64_t explicit_budget = p->struct_size >= offsetof(kev_backend_params, kv_budget_bytes) + sizeof(p->kv_budget_bytes)
        ? p->kv_budget_bytes : 0;
    const int auto_flag = p->struct_size >= offsetof(kev_backend_params, kv_budget_auto) + sizeof(p->kv_budget_auto)
        ? p->kv_budget_auto : 0;
    if (explicit_budget) {
        out = explicit_budget;
        return true;
    }
    if (!auto_flag) return true;
    return default_budget(model, path, out, error);
}

} // namespace kev_backend_model_size
