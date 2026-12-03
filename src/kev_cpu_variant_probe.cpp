#include "kev_backend.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

int wmain(int argc, wchar_t ** argv) {
    if (argc != 2) return 2;
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    HMODULE module = LoadLibraryW(argv[1]);
    if (!module) return 3;
    using kat_fn = int (*)();
    auto kat = reinterpret_cast<kat_fn>(GetProcAddress(module, "kev_cpu_variant_kat"));
    auto meta = reinterpret_cast<decltype(&kev_backend_get_meta)>(GetProcAddress(module, "kev_backend_get_meta"));
    auto ops = reinterpret_cast<decltype(&kev_backend_get_ops)>(GetProcAddress(module, "kev_backend_get_ops"));
    if (!kat || !meta || !ops ||
        !GetProcAddress(module, "kev_backend_create") ||
        !GetProcAddress(module, "kev_backend_destroy") ||
        !GetProcAddress(module, "kev_backend_get_chat_data")) return 4;
    if (kat() != 0) return 5;
    const auto m = meta();
    const auto o = ops();
    if (m.abi_version != KEV_BACKEND_ABI_VERSION || m.struct_size != sizeof(m) ||
        o.struct_size != sizeof(o) || !o.init || !o.destroy) return 6;
    return 0;
}

#else
#include <dlfcn.h>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    void * module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module) return 3;
    using kat_fn = int (*)();
    auto kat = reinterpret_cast<kat_fn>(dlsym(module, "kev_cpu_variant_kat"));
    auto meta = reinterpret_cast<decltype(&kev_backend_get_meta)>(dlsym(module, "kev_backend_get_meta"));
    auto ops = reinterpret_cast<decltype(&kev_backend_get_ops)>(dlsym(module, "kev_backend_get_ops"));
    if (!kat || !meta || !ops ||
        !dlsym(module, "kev_backend_create") ||
        !dlsym(module, "kev_backend_destroy") ||
        !dlsym(module, "kev_backend_get_chat_data")) return 4;
    if (kat() != 0) return 5;
    const auto m = meta();
    const auto o = ops();
    if (m.abi_version != KEV_BACKEND_ABI_VERSION || m.struct_size != sizeof(m) ||
        o.struct_size != sizeof(o) || !o.init || !o.destroy) return 6;
    return 0;
}
#endif
