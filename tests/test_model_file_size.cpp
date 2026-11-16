#include "../src/kev_backend_model_size.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

static void check(bool ok, const std::string & message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

static void write_gguf(const fs::path & path, int count, int index, bool wrong_type = false) {
    gguf_context * ctx = gguf_init_empty();
    check(ctx != nullptr, "cannot create GGUF fixture");
    if (count >= 0) {
        if (wrong_type) gguf_set_val_u32(ctx, "split.count", static_cast<uint32_t>(count));
        else gguf_set_val_u16(ctx, "split.count", static_cast<uint16_t>(count));
    }
    if (index >= 0) gguf_set_val_u16(ctx, "split.no", static_cast<uint16_t>(index));
    check(gguf_write_to_file(ctx, path.string().c_str(), true), "cannot write GGUF fixture");
    gguf_free(ctx);
}

int main() {
    const fs::path dir = fs::current_path() /
        ("kev-model-size-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(dir), "cannot create fixture directory");
    struct cleanup {
        fs::path dir;
        ~cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup_dir{dir};

    using kev_backend_model_size::file_bytes;
    using kev_backend_model_size::split_metadata;
    uint64_t bytes = 0;
    std::string error;
    auto run = [&](const fs::path & path, split_metadata metadata) {
        bytes = 99;
        return file_bytes(path.string().c_str(), metadata, bytes, error);
    };

    // A split-looking name without split metadata remains a single file.
    const auto single = dir / "single-00001-of-00003.gguf";
    write_gguf(single, -1, -1);
    check(run(single, {}) && bytes == fs::file_size(single), "single-file size: " + error);
    check(!run(single, {true, 2, true, 0}) && bytes == 0, "loaded metadata mismatch must fail");

    const auto first = dir / "model-00001-of-00003.gguf";
    const auto second = dir / "model-00002-of-00003.gguf";
    const auto third = dir / "model-00003-of-00003.gguf";
    write_gguf(first, 3, 0);
    write_gguf(second, 3, 1);
    write_gguf(third, 3, 2);
    const split_metadata loaded{true, 3, true, 0};
    check(run(first, loaded) && bytes == fs::file_size(first) + fs::file_size(second) + fs::file_size(third),
          "split model size: " + error);
    fs::remove(third);
    check(!run(first, loaded) && bytes == 0, "missing split must fail closed");
    write_gguf(third, 3, 1);
    check(!run(first, loaded) && bytes == 0, "wrong split index must fail");
    write_gguf(third, 4, 2);
    check(!run(first, loaded) && bytes == 0, "wrong split count must fail");
    write_gguf(third, 3, 2, true);
    check(!run(first, loaded) && bytes == 0, "wrong split metadata type must fail");
    write_gguf(third, -1, 2);
    check(run(first, loaded), "subsidiary split without optional count should match loader: " + error);

    const auto wrong_path = dir / "not-a-split.gguf";
    write_gguf(wrong_path, 3, 0);
    check(!run(wrong_path, loaded) && bytes == 0, "split metadata with invalid path must fail");
    write_gguf(wrong_path, 3, -1);
    check(!run(wrong_path, {true, 3, false, 0}) && bytes == 0, "missing first index must fail");
    write_gguf(wrong_path, 0, 0);
    check(!run(wrong_path, {true, 0, true, 0}) && bytes == 0, "zero split count must fail");

    uint64_t budget = 99;
    check(!kev_backend_model_size::default_budget(nullptr, single.string().c_str(), budget, error) && budget == 0,
          "unloaded model must fail closed");
    std::cout << "model file size tests passed\n";
}
