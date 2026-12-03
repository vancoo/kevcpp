#include "../src/kev_backend.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <cwchar>

int wmain(int argc, wchar_t ** argv) {
    if (argc != 3) return 2;
    HMODULE module = LoadLibraryW(argv[1]);
    if (!module) return 3;
    auto meta = reinterpret_cast<decltype(&kev_backend_get_meta)>(GetProcAddress(module, "kev_backend_get_meta"));
    auto ops = reinterpret_cast<decltype(&kev_backend_get_ops)>(GetProcAddress(module, "kev_backend_get_ops"));
    auto create = reinterpret_cast<decltype(&kev_backend_create)>(GetProcAddress(module, "kev_backend_create"));
    auto destroy = reinterpret_cast<decltype(&kev_backend_destroy)>(GetProcAddress(module, "kev_backend_destroy"));
    if (!meta || !ops || !create || !destroy) return 4;
    const auto m = meta();
    if (std::wcscmp(argv[2], L"fail") == 0) return m.abi_version == 0 && !create() ? 0 : 5;
    if (m.abi_version != KEV_BACKEND_ABI_VERSION || !m.name || std::strcmp(m.name, "cpu") != 0) return 6;
    const auto o = ops();
    if (o.struct_size < sizeof(o) || !o.init || !o.destroy) return 7;
    kev_backend_t * b = create();
    if (!b) return 8;
    kev_backend_params p{};
    p.struct_size = sizeof(p);
    p.model_path = "this-model-must-not-exist.gguf";
    char error[512] = {};
    const int rc = o.init(b, &p, error, sizeof(error));
    destroy(b);
    if (!rc || !std::strstr(error, "failed to load model")) {
        std::fprintf(stderr, "unexpected init result %d: %s\n", rc, error);
        return 9;
    }
    return 0;
}
