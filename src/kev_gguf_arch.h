#pragma once

#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>

namespace kev {
namespace gguf_arch_detail {

// Limits bound allocations and parsing work without loading metadata values.
constexpr uint64_t max_keys = 100000;
constexpr uint64_t max_key_bytes = 16 * 1024 * 1024;
constexpr uint64_t max_string_bytes = 64 * 1024 * 1024;

class reader {
public:
    explicit reader(const std::string & path) : file_(path, std::ios::binary | std::ios::ate) {
        if (!file_) return;
        const auto end = file_.tellg();
        if (end < 0) return;
        size_ = static_cast<uint64_t>(end);
        file_.seekg(0, std::ios::beg);
        valid_ = static_cast<bool>(file_);
    }

    bool valid() const { return valid_; }

    bool read(char * data, uint64_t size) {
        if (!valid_ || size > size_ - pos_ || size > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) return false;
        if (size && !file_.read(data, static_cast<std::streamsize>(size))) return false;
        pos_ += size;
        return true;
    }

    bool skip(uint64_t size) {
        if (!valid_ || size > size_ - pos_) return false;
        const uint64_t next = pos_ + size;
        if (next > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) return false;
        file_.seekg(static_cast<std::streamoff>(next), std::ios::beg);
        if (!file_) return false;
        pos_ = next;
        return true;
    }

    bool integer(unsigned bytes, uint64_t & value) {
        char buf[8];
        if (!read(buf, bytes)) return false;
        value = 0;
        for (unsigned i = 0; i < bytes; ++i) value |= uint64_t(static_cast<unsigned char>(buf[i])) << (8 * i);
        return true;
    }

    bool string(std::string * out, uint64_t limit) {
        uint64_t size;
        if (!integer(8, size) || size > limit || size > size_ - pos_) return false;
        if (!out) return skip(size);
        out->resize(static_cast<size_t>(size));
        return read(size ? &(*out)[0] : nullptr, size);
    }

    bool bools(uint64_t count) {
        char buf[4096];
        while (count) {
            const uint64_t n = count < sizeof(buf) ? count : sizeof(buf);
            if (!read(buf, n)) return false;
            for (uint64_t i = 0; i < n; ++i) if (static_cast<unsigned char>(buf[i]) > 1) return false;
            count -= n;
        }
        return true;
    }

private:
    std::ifstream file_;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
    bool valid_ = false;
};

inline bool value(reader & r, uint64_t type, uint64_t count) {
    if (type == 8) {
        for (uint64_t i = 0; i < count; ++i) if (!r.string(nullptr, max_string_bytes)) return false;
        return true;
    }
    if (type == 7) return r.bools(count);
    uint64_t width = 0;
    switch (type) {
        case 0: case 1: width = 1; break;
        case 2: case 3: width = 2; break;
        case 4: case 5: case 6: width = 4; break;
        case 10: case 11: case 12: width = 8; break;
        default: return false;
    }
    return count <= UINT64_MAX / width && r.skip(count * width);
}

} // namespace gguf_arch_detail

// Validates the metadata section only; tensor descriptors and data are not read.
// On failure arch is empty and err, when supplied, contains a diagnostic.
inline bool read_gguf_arch(const std::string & path, std::string & arch, std::string * err) {
    using namespace gguf_arch_detail;
    // Copy the path first so it may alias either output argument.
    const std::string input = path;
    arch.clear();
    if (err) err->clear();
    auto fail = [&](const char * message) {
        arch.clear();
        if (err) *err = message;
        return false;
    };
    try {
        reader r(input);
        if (!r.valid()) return fail("cannot open GGUF file");
        char magic[4];
        uint64_t version, tensors, keys;
        if (!r.read(magic, 4) || std::string(magic, 4) != "GGUF" ||
            !r.integer(4, version) || (version != 2 && version != 3) ||
            !r.integer(8, tensors) || tensors > INT64_MAX ||
            !r.integer(8, keys) || keys > max_keys) return fail("invalid or truncated GGUF header");

        std::unordered_set<std::string> seen;
        uint64_t key_bytes = 0;
        bool found = false;
        std::string result;
        for (uint64_t i = 0; i < keys; ++i) {
            std::string key;
            uint64_t type;
            if (!r.string(&key, max_key_bytes - key_bytes) || key.empty() ||
                key.find('\0') != std::string::npos) return fail("invalid GGUF metadata key");
            key_bytes += key.size();
            if (!seen.insert(key).second) return fail("duplicate GGUF metadata key");
            if (!r.integer(4, type)) return fail("truncated GGUF metadata type");
            if (key == "general.architecture") {
                if (type != 8 || !r.string(&result, max_string_bytes) || result.empty() ||
                    result.find('\0') != std::string::npos) return fail("invalid general.architecture");
                found = true;
            } else if (type == 9) {
                uint64_t element_type, count;
                if (!r.integer(4, element_type) || !r.integer(8, count) ||
                    !value(r, element_type, count)) return fail("invalid or truncated GGUF array");
            } else if (!value(r, type, 1)) {
                return fail("invalid or truncated GGUF metadata value");
            }
        }
        if (!found) return fail("missing general.architecture");
        arch = result;
        return true;
    } catch (const std::exception &) {
        return fail("cannot read GGUF metadata");
    }
}

inline bool resolve_model_backend(const std::string & requested_name, const std::string & path,
                                  std::string & selected, std::string * err) {
    const std::string requested = requested_name.empty() ? "cpu" : requested_name;
    selected = requested;
    if (err) err->clear();
    if (requested != "cpu" && requested != "cuda" && requested != "cuda0" && requested != "vulkan" &&
        requested != "gpu" && requested != "llamacpp-gpu") return true;
    std::string arch, probe_error;
    if (!read_gguf_arch(path, arch, &probe_error)) {
        if (err) *err = "cannot select backend for '" + path + "': " + probe_error;
        return false;
    }
    if (arch == "sensenova_loop") {
        if (requested == "gpu" || requested == "llamacpp-gpu") {
            if (err) *err = "SenseNova is not supported on the HIP gpu backend; select cpu, cuda, or vulkan";
            return false;
        }
        selected = requested == "cpu" ? "sensenova-cpu" :
                   requested == "vulkan" ? "sensenova-vulkan" : "sensenova-cuda";
    }
    return true;
}

} // namespace kev
