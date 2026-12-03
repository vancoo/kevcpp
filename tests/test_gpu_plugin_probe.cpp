#include "../src/kev_backend.h"

#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) return 2;
#ifdef _WIN32
    auto lib = LoadLibraryA(argv[1]);
    auto symbol = [&](const char * name) { return reinterpret_cast<void *>(GetProcAddress(lib, name)); };
#else
    auto lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    auto symbol = [&](const char * name) { return dlsym(lib, name); };
#endif
    if (!lib) { std::fprintf(stderr, "cannot load plugin\n"); return 1; }
    if (!std::strncmp(argv[2], "probe:", 6)) {
        auto probe = reinterpret_cast<int (*)()>(symbol("kev_backend_probe_v1"));
        if (!probe) return 1;
        const int first = probe();
        const int second = probe();
        const int expected = argv[2][6] - '0';
        std::printf("probe=%d repeat=%d expected=%d\n", first, second, expected);
        return first == expected && second == expected ? 0 : 1;
    }
    auto get_ops = reinterpret_cast<kev_backend_ops (*)()>(symbol("kev_backend_get_ops"));
    if (!get_ops) { std::fprintf(stderr, "missing backend ops\n"); return 1; }
    const auto ops = get_ops();
    kev_backend_t * backend = nullptr;
    if (!ops.create || !ops.init || !ops.destroy || ops.create(&backend) || !backend) return 1;
    kev_backend_params params{};
    params.struct_size = sizeof(params);
    params.model_path = argc == 4 ? argv[3] : "nonexistent-gpu-probe-model.gguf";
    params.n_gpu_layers = !std::strcmp(argv[2], "requires nonzero n_gpu_layers") ? 0 : -1;
    if (!std::strcmp(argv[2], "cpu-positive")) params.n_gpu_layers = 1;
    const bool cpu_decode = !std::strcmp(argv[2], "cpu-decode");
    if (cpu_decode) {
        params.n_gpu_layers = 0;
        params.lm_head = 1;
        params.n_ctx = 1024;
        params.n_seq_max = 1;
        params.n_batch = params.n_ubatch = 128;
        params.n_threads = 4;
    }
    char error[1024] = {};
    int rc = ops.init(backend, &params, error, sizeof(error));
    if (cpu_decode && !rc) {
        const char * text = "The quick brown fox jumps over the lazy dog. ";
        std::vector<int32_t> tokens(128);
        const int n = ops.tokenize(backend, text, -1, true, false, tokens.data(), int(tokens.size()), error, sizeof(error));
        if (n <= 0) rc = 1;
        else {
            tokens.resize(128);
            for (int i = n; i < 128; ++i) tokens[i] = tokens[i % n];
            const int32_t pos = 127;
            kev_backend_decode_seq decode{tokens.data(), 128, 0, 0, &pos, 1};
            rc = ops.decode_seq(backend, &decode, error, sizeof(error));
        }
        std::printf("decode=%d error=%s\n", rc, error);
        ops.destroy(backend);
        return rc != 0;
    }
    if (!std::strcmp(argv[2], "success")) {
        std::printf("init=%d error=%s\n", rc, error);
        ops.destroy(backend);
        return rc != 0;
    }
    ops.destroy(backend);
    std::printf("init=%d error=%s\n", rc, error);
    if (!std::strcmp(argv[2], "cpu-positive") || !std::strcmp(argv[2], "cpu-negative"))
        return rc != 0 && std::strstr(error, "CPU backend does not support GPU offload") ? 0 : 1;
    return rc != 0 && std::strstr(error, argv[2]) ? 0 : 1;
}
