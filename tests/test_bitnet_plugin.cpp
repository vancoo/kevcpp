#include "../src/kev_backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
#ifdef _WIN32
    auto lib = LoadLibraryA(argv[1]);
    auto symbol = [&](const char * name) { return reinterpret_cast<void *>(GetProcAddress(lib, name)); };
#else
    auto lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    auto symbol = [&](const char * name) { return dlsym(lib, name); };
#endif
    if (!lib) { std::fprintf(stderr, "plugin load failed\n"); return 1; }
    auto meta_fn = reinterpret_cast<kev_backend_meta (*)()>(symbol("kev_backend_get_meta"));
    auto ops_fn = reinterpret_cast<kev_backend_ops (*)()>(symbol("kev_backend_get_ops"));
    auto chat_fn = reinterpret_cast<kev_backend_chat_data_fn>(symbol("kev_backend_get_chat_data"));
    if (!meta_fn || !ops_fn || !chat_fn || !symbol("kev_backend_create") || !symbol("kev_backend_destroy")) return 1;
    const auto meta = meta_fn();
    const auto ops = ops_fn();
    if (meta.abi_version != KEV_BACKEND_ABI_VERSION || std::strcmp(meta.name, "cpu") ||
        !std::strstr(meta.version, "bitnet") || !(meta.capabilities & KEV_BACKEND_CAP_KV_BUDGET) ||
        ops.struct_size != sizeof(ops) || !ops.create || !ops.destroy || !ops.init) return 1;

    kev_backend_t * backend = nullptr;
    if (ops.create(&backend) || !backend) return 1;
    char err[256] = {};
    kev_backend_params p{};
    p.struct_size = sizeof(p);
    p.model_path = "unused.gguf";
    if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "LM head")) return 1;
    p.lm_head = 1;
    p.n_gpu_layers = 1;
    if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "GPU offload")) return 1;
    p.n_gpu_layers = 0;
    ggml_context * tensors = ggml_init({1024 * 1024, nullptr, false});
    gguf_context * gguf = gguf_init_empty();
    ggml_tensor * weight = ggml_new_tensor_2d(tensors, GGML_TYPE_I2_S, 128, 19);
    ggml_set_name(weight, "invalid.weight");
    gguf_add_tensor(gguf, weight);
    if (!gguf_write_to_file(gguf, argv[2], false)) return 1;
    p.model_path = argv[2];
    err[0] = '\0';
    if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "unsupported I2_S tensor shape")) return 1;
    gguf_set_val_u16(gguf, "split.count", 2);
    if (!gguf_write_to_file(gguf, argv[2], false)) return 1;
    err[0] = '\0';
    if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "split GGUF")) return 1;
    gguf_free(gguf);
    ggml_free(tensors);
    // Metadata-only tensor: reject the first aligned K above the safe limit.
    tensors = ggml_init({1024 * 1024, nullptr, true});
    gguf = gguf_init_empty();
    weight = ggml_new_tensor_2d(tensors, GGML_TYPE_I2_S, 5592448, 4);
    ggml_set_name(weight, "oversized.weight");
    gguf_add_tensor(gguf, weight);
    if (!gguf_write_to_file(gguf, argv[2], true)) return 1;
    err[0] = '\0';
    if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "unsupported I2_S tensor shape")) return 1;
    gguf_free(gguf);
    ggml_free(tensors);
    for (ggml_type type : {GGML_TYPE_TL1, GGML_TYPE_TL2, GGML_TYPE_I8_S}) {
        tensors = ggml_init({1024 * 1024, nullptr, false});
        gguf = gguf_init_empty();
        weight = ggml_new_tensor_2d(tensors, type, 384, 4);
        ggml_set_name(weight, "unsupported.weight");
        gguf_add_tensor(gguf, weight);
        if (!gguf_write_to_file(gguf, argv[2], false)) return 1;
        err[0] = '\0';
        if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "unsupported BitNet tensor type")) return 1;
        gguf_free(gguf);
        ggml_free(tensors);
    }
    // Mixed-type file: the file-level type claims I2_S while a TL2 tensor is present.
    tensors = ggml_init({1024 * 1024, nullptr, false});
    gguf = gguf_init_empty();
    weight = ggml_new_tensor_2d(tensors, GGML_TYPE_I2_S, 384, 4);
    ggml_set_name(weight, "valid.weight");
    gguf_add_tensor(gguf, weight);
    weight = ggml_new_tensor_2d(tensors, GGML_TYPE_TL2, 384, 4);
    ggml_set_name(weight, "mixed.weight");
    gguf_add_tensor(gguf, weight);
    gguf_set_val_u32(gguf, "general.file_type", uint32_t(LLAMA_FTYPE_MOSTLY_I2_S));
    if (!gguf_write_to_file(gguf, argv[2], false)) return 1;
    err[0] = '\0';
    if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "unsupported BitNet tensor type tl2")) return 1;
    gguf_free(gguf);
    ggml_free(tensors);
    for (uint32_t type : {uint32_t(LLAMA_FTYPE_MOSTLY_TL1), uint32_t(LLAMA_FTYPE_MOSTLY_TL2)}) {
        tensors = ggml_init({1024 * 1024, nullptr, false});
        gguf = gguf_init_empty();
        weight = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, 128, 4);
        ggml_set_name(weight, "ordinary.weight");
        gguf_add_tensor(gguf, weight);
        gguf_set_val_u32(gguf, "general.file_type", type);
        if (!gguf_write_to_file(gguf, argv[2], false)) return 1;
        err[0] = '\0';
        if (!ops.init(backend, &p, err, sizeof(err)) || !std::strstr(err, "TL1/TL2 model formats")) return 1;
        gguf_free(gguf);
        ggml_free(tensors);
    }
    std::remove(argv[2]);
    size_t needed = 0;
    if (!chat_fn(backend, KEV_BACKEND_CHAT_TEMPLATE, nullptr, 0, &needed, err, sizeof(err))) return 1;
    ops.destroy(backend);
    std::printf("BitNet plugin ABI and unsupported options: PASS\n");
    return 0;
}
