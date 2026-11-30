#include "../src/kev_gguf_arch.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using bytes = std::vector<unsigned char>;

static void check(bool ok, const std::string & message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}

static void number(bytes & out, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) out.push_back(static_cast<unsigned char>(value >> (8 * i)));
}

static void text(bytes & out, const std::string & value) {
    number(out, value.size(), 8);
    out.insert(out.end(), value.begin(), value.end());
}

static bytes header(uint32_t version, uint64_t keys, uint64_t tensors = 0) {
    bytes out{'G', 'G', 'U', 'F'};
    number(out, version, 4);
    number(out, tensors, 8);
    number(out, keys, 8);
    return out;
}

static void key(bytes & out, const std::string & name, uint32_t type) {
    text(out, name);
    number(out, type, 4);
}

static void architecture(bytes & out, const std::string & value = "llama") {
    key(out, "general.architecture", 8);
    text(out, value);
}

struct fixture_file {
    std::filesystem::path path = std::filesystem::current_path() /
        ("kev_gguf_arch_" + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()) + ".gguf");
    ~fixture_file() { std::error_code ec; std::filesystem::remove(path, ec); }

    void write(const bytes & data) const {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        check(static_cast<bool>(file), "cannot create fixture");
        if (!data.empty()) file.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
        check(static_cast<bool>(file), "cannot write fixture");
    }
};

static void probe(const fixture_file & file, const bytes & data, bool expected, const std::string & name,
                  const std::string & expected_arch = "llama") {
    file.write(data);
    std::string arch = "stale", err = "stale";
    const bool ok = kev::read_gguf_arch(file.path.string(), arch, &err);
    check(ok == expected, name + ": unexpected result: " + err);
    check(expected ? arch == expected_arch && err.empty() : arch.empty() && !err.empty(), name + ": output contract");
    std::string no_err = "stale";
    check(kev::read_gguf_arch(file.path.string(), no_err, nullptr) == expected, name + ": null error pointer");
    check(expected ? no_err == expected_arch : no_err.empty(), name + ": null error output");
}

int main() {
    fixture_file file;
    for (uint32_t version : {2u, 3u}) {
        bytes all = header(version, 26, 1);
        for (uint32_t type = 0; type <= 12; ++type) {
            if (type == 9) continue;
            const unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            key(all, "scalar." + std::to_string(type), type);
            if (type == 8) text(all, "variable string");
            else number(all, type == 7 ? 1 : 0x12, widths[type]);
            key(all, "array." + std::to_string(type), 9);
            number(all, type, 4);
            number(all, 2, 8);
            if (type == 8) { text(all, ""); text(all, "longer string"); }
            else { number(all, 0, widths[type]); number(all, 1, widths[type]); }
        }
        architecture(all);
        key(all, "after.arch", 8);
        text(all, "checked too");
        probe(file, all, true, "all types v" + std::to_string(version));
        for (size_t n = 0; n < all.size(); ++n) {
            probe(file, bytes(all.begin(), all.begin() + n), false, "truncated at " + std::to_string(n));
        }
    }

    bytes valid = header(3, 1);
    architecture(valid, "custom_arch");
    probe(file, valid, true, "valid", "custom_arch");

    bytes invalid = valid;
    invalid[0] = 'X';
    probe(file, invalid, false, "bad magic");
    for (uint32_t version : {0u, 1u, 4u, 0x03000000u}) {
        invalid = header(version, 1); architecture(invalid);
        probe(file, invalid, false, "bad version");
    }
    invalid = header(3, 1, UINT64_MAX); architecture(invalid);
    probe(file, invalid, false, "negative tensor count");
    invalid = header(3, UINT64_MAX);
    probe(file, invalid, false, "excessive key count");
    invalid = header(3, 0);
    probe(file, invalid, false, "missing architecture");
    invalid = header(3, 2); architecture(invalid); architecture(invalid);
    probe(file, invalid, false, "duplicate architecture");
    invalid = header(3, 3); architecture(invalid); key(invalid, "x", 0); number(invalid, 1, 1); key(invalid, "x", 0); number(invalid, 1, 1);
    probe(file, invalid, false, "duplicate other key");
    invalid = header(3, 1); architecture(invalid, "");
    probe(file, invalid, false, "empty architecture");
    invalid = header(3, 1); architecture(invalid, std::string("foo\0bar", 7));
    probe(file, invalid, false, "embedded NUL architecture");
    invalid = header(3, 1); key(invalid, "general.architecture", 4); number(invalid, 3, 4);
    probe(file, invalid, false, "wrong architecture type");
    invalid = header(3, 2); architecture(invalid); key(invalid, "", 0); number(invalid, 0, 1);
    probe(file, invalid, false, "empty key");
    invalid = header(3, 2); architecture(invalid); key(invalid, std::string("bad\0key", 7), 0); number(invalid, 0, 1);
    probe(file, invalid, false, "NUL key");
    invalid = header(3, 2); architecture(invalid); key(invalid, "unknown", 13);
    probe(file, invalid, false, "unknown type after architecture");
    invalid = header(3, 2); architecture(invalid); key(invalid, "bool", 7); number(invalid, 2, 1);
    probe(file, invalid, false, "invalid bool");
    for (uint32_t element_type : {9u, 13u, UINT32_MAX}) {
        invalid = header(3, 2); architecture(invalid); key(invalid, "array", 9); number(invalid, element_type, 4); number(invalid, 0, 8);
        probe(file, invalid, false, "invalid array type even when empty");
    }
    invalid = header(3, 2); architecture(invalid); key(invalid, "array", 9); number(invalid, 7, 4); number(invalid, 2, 8); number(invalid, 0, 1); number(invalid, 255, 1);
    probe(file, invalid, false, "invalid bool array");
    invalid = header(3, 2); architecture(invalid); key(invalid, "array", 9); number(invalid, 12, 4); number(invalid, UINT64_MAX, 8);
    probe(file, invalid, false, "excessive array length");
    invalid = header(3, 2); architecture(invalid); key(invalid, "array", 9); number(invalid, 8, 4); number(invalid, 1, 8); number(invalid, UINT64_MAX, 8);
    probe(file, invalid, false, "excessive array string length");
    invalid = header(3, 1); number(invalid, UINT64_MAX, 8);
    probe(file, invalid, false, "excessive key length");
    invalid = header(3, 1); key(invalid, "general.architecture", 8); number(invalid, UINT64_MAX, 8);
    probe(file, invalid, false, "excessive architecture length");
    invalid = header(3, 2); architecture(invalid); key(invalid, "other", 8); number(invalid, 100, 8); number(invalid, 0, 1);
    probe(file, invalid, false, "seek past EOF");
    invalid = header(3, 2); architecture(invalid); key(invalid, "array", 9); number(invalid, 4, 4); number(invalid, 4, 8); number(invalid, 0, 4);
    probe(file, invalid, false, "fixed array past EOF");
    invalid = header(3, 2); architecture(invalid); key(invalid, "other", 8); number(invalid, 64 * 1024 * 1024 + 1, 8);
    invalid.resize(invalid.size() + 64 * 1024 * 1024 + 1, 0);
    probe(file, invalid, false, "string limit even with sufficient data");

    std::string arch = "stale", err = "stale";
    check(!kev::read_gguf_arch(file.path.string() + ".missing", arch, &err) && arch.empty() && !err.empty(), "missing file");
    file.write(valid);
    std::string path_as_arch = file.path.string();
    check(kev::read_gguf_arch(path_as_arch, path_as_arch, &err) && path_as_arch == "custom_arch", "aliased path");
    for (const std::string & hardware : {"cpu", "cuda", "cuda0", "vulkan"}) {
        std::string selected;
        check(kev::resolve_model_backend(hardware, file.path.string(), selected, &err) && selected == hardware, "ordinary model route");
        bytes sense = header(3, 1); architecture(sense, "sensenova_loop");
        file.write(sense);
        const std::string expected = hardware == "cpu" ? "sensenova-cpu" : hardware == "vulkan" ? "sensenova-vulkan" : "sensenova-cuda";
        check(kev::resolve_model_backend(hardware, file.path.string(), selected, &err) && selected == expected, "SenseNova model route");
        file.write(valid);
    }
    std::string selected;
    check(!kev::resolve_model_backend("cpu", file.path.string() + ".missing", selected, &err) && !err.empty(), "missing model route fails");
    bytes sense = header(3, 1); architecture(sense, "sensenova_loop"); file.write(sense);
    check(!kev::resolve_model_backend("gpu", file.path.string(), selected, &err) && err.find("HIP") != std::string::npos, "unsupported HIP route fails");
    check(kev::resolve_model_backend("ik", "unused", selected, &err) && selected == "ik", "explicit backend unchanged");
    std::cout << "GGUF architecture tests passed\n";
}
