#include "kev_backend.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <intrin.h>

namespace {
struct Selection {
    HMODULE module = nullptr;
    decltype(&kev_backend_get_meta) meta = nullptr;
    decltype(&kev_backend_get_ops) ops = nullptr;
    decltype(&kev_backend_create) create = nullptr;
    decltype(&kev_backend_destroy) destroy = nullptr;
    kev_backend_chat_data_fn chat = nullptr;
};

std::wstring module_dir() {
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&module_dir), &self)) return {};
    std::vector<wchar_t> path(32768);
    DWORD n = GetModuleFileNameW(self, path.data(), static_cast<DWORD>(path.size()));
    if (!n || n >= path.size()) return {};
    std::wstring result(path.data(), n);
    const auto pos = result.find_last_of(L"\\/");
    return pos == std::wstring::npos ? std::wstring() : result.substr(0, pos);
}

int cpu_level() {
    int r[4] = {};
    __cpuid(r, 0);
    const int max_leaf = r[0];
    if (max_leaf < 1) return 0;
    __cpuidex(r, 1, 0);
    const unsigned ecx = static_cast<unsigned>(r[2]);
    const unsigned required = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    if ((ecx & required) != required || (_xgetbv(0) & 6) != 6 || max_leaf < 7) return 0;
    __cpuidex(r, 7, 0);
    const unsigned ebx = static_cast<unsigned>(r[1]);
    // MSVC /arch:AVX2 and /arch:AVX512 may also emit BMI instructions.
    if ((ebx & ((1u << 3) | (1u << 5) | (1u << 8))) !=
        ((1u << 3) | (1u << 5) | (1u << 8))) return 0;
    const unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    return (ebx & avx512) == avx512 && (_xgetbv(0) & 0xe6) == 0xe6 ? 2 : 1;
}

bool probe(const std::wstring & dir, const std::wstring & candidate) {
    const std::wstring helper = dir + L"\\kev-cpu-variant-probe.exe";
    std::wstring command = L"\"" + helper + L"\" \"" + candidate + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(helper.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &pi)) return false;
    const DWORD wait = WaitForSingleObject(pi.hProcess, 30000);
    DWORD code = 1;
    if (wait != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
    } else if (!GetExitCodeProcess(pi.hProcess, &code)) {
        code = 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return wait == WAIT_OBJECT_0 && code == 0;
}

Selection & selected() {
    static Selection result;
    static std::once_flag once;
    std::call_once(once, [] {
        const std::wstring dir = module_dir();
        if (dir.empty()) return;
        if (GetModuleHandleW(L"llama.dll") || GetModuleHandleW(L"ggml.dll") || GetModuleHandleW(L"ggml-base.dll")) {
            std::fprintf(stderr, "[kev] CPU dispatcher requires a llama-free host\n");
            return;
        }
        const char * forced = std::getenv("KEV_CPU_VARIANT");
        const std::string name = forced ? forced : "";
        if (!name.empty() && name != "auto" && name != "x64" && name != "avx2" && name != "avx512") {
            std::fprintf(stderr, "[kev] invalid KEV_CPU_VARIANT='%s'\n", name.c_str());
            return;
        }
        const int level = cpu_level();
        struct Candidate { const char * name; const wchar_t * file; int level; };
        const Candidate candidates[] = {
            {"avx512", L"kev-backend-cpu-avx512.dll", 2},
            {"avx2", L"kev-backend-cpu-avx2.dll", 1},
            {"x64", L"kev-backend-cpu-x64.dll", 0},
        };
        for (const auto & candidate : candidates) {
            if (candidate.level > level || (!name.empty() && name != "auto" && name != candidate.name)) continue;
            const std::wstring path = dir + L"\\" + candidate.file;
            if (!probe(dir, path)) {
                std::fprintf(stderr, "[kev] cpu variant %s rejected by isolated KAT\n", candidate.name);
                continue;
            }
            HMODULE module = LoadLibraryW(path.c_str());
            if (!module) continue;
            Selection s;
            s.module = module;
            s.meta = reinterpret_cast<decltype(s.meta)>(GetProcAddress(module, "kev_backend_get_meta"));
            s.ops = reinterpret_cast<decltype(s.ops)>(GetProcAddress(module, "kev_backend_get_ops"));
            s.create = reinterpret_cast<decltype(s.create)>(GetProcAddress(module, "kev_backend_create"));
            s.destroy = reinterpret_cast<decltype(s.destroy)>(GetProcAddress(module, "kev_backend_destroy"));
            s.chat = reinterpret_cast<decltype(s.chat)>(GetProcAddress(module, "kev_backend_get_chat_data"));
            if (!s.meta || !s.ops || !s.create || !s.destroy || !s.chat) {
                FreeLibrary(module);
                continue;
            }
            result = s;
            std::fprintf(stderr, "[kev] cpu variant %s selected (isolated KAT passed)\n", candidate.name);
            return;
        }
        std::fprintf(stderr, "[kev] no compatible KAT-verified CPU variant\n");
    });
    return result;
}
} // namespace

#else // !_WIN32: POSIX (Linux) implementation of the same dispatcher contract.

#include <dlfcn.h>
#include <cpuid.h>
#include <cerrno>
#include <csignal>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
struct Selection {
    void * module = nullptr;
    decltype(&kev_backend_get_meta) meta = nullptr;
    decltype(&kev_backend_get_ops) ops = nullptr;
    decltype(&kev_backend_create) create = nullptr;
    decltype(&kev_backend_destroy) destroy = nullptr;
    kev_backend_chat_data_fn chat = nullptr;
};

std::string module_dir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&module_dir), &info) == 0 || !info.dli_fname) return {};
    std::string result(info.dli_fname);
    const auto pos = result.find_last_of('/');
    return pos == std::string::npos ? std::string() : result.substr(0, pos);
}

// Conservative feature contract mirroring the MSVC dispatcher: level 1 needs
// the full Haswell set (SSE3/SSSE3/SSE4.1/4.2/MOVBE/POPCNT/XSAVE/OSXSAVE/AVX/
// FMA/F16C plus BMI1/BMI2/AVX2 and OS AVX state), level 2 additionally needs
// AVX-512 F/DQ/CD/BW/VL and OS ZMM state. GCC -mavx2/-mavx512 may emit BMI and
// other associated instructions just like MSVC /arch, so the same strict gate
// applies before a candidate can be loaded.
int cpu_level() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0) return 0;
    const unsigned max_leaf = eax;
    if (max_leaf < 7) return 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) return 0;
    const unsigned ecx1 = ecx;
    unsigned long long xcr0 = 0;
    if ((ecx1 & ((1u << 26) | (1u << 27))) == ((1u << 26) | (1u << 27))) {
        unsigned int a = 0, d = 0;
        __asm__ volatile ("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
        xcr0 = (static_cast<unsigned long long>(d) << 32) | a;
    }
    const unsigned ecx_required = (1u << 0) | (1u << 9) | (1u << 12) |
        (1u << 19) | (1u << 20) | (1u << 22) | (1u << 23) |
        (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    if ((ecx1 & ecx_required) != ecx_required || (xcr0 & 6) != 6) return 0;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) return 0;
    const unsigned ebx7 = ebx;
    if ((ebx7 & ((1u << 3) | (1u << 5) | (1u << 8))) !=
        ((1u << 3) | (1u << 5) | (1u << 8))) return 0;
    const unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    return (ebx7 & avx512) == avx512 && (xcr0 & 0xe6) == 0xe6 ? 2 : 1;
}

bool probe(const std::string & dir, const std::string & candidate) {
    const std::string helper = dir + "/kev-cpu-variant-probe";
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        execl(helper.c_str(), helper.c_str(), candidate.c_str(), static_cast<char *>(nullptr));
        _exit(127);
    }
    alarm(30);
    int status = 0;
    pid_t r;
    while ((r = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {
    }
    alarm(0);
    if (r < 0) {
        kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

Selection & selected() {
    static Selection result;
    static std::once_flag once;
    std::call_once(once, [] {
        const std::string dir = module_dir();
        if (dir.empty()) return;
        bool host_has_llama = false;
        for (const char * name : {"libllama.so", "libggml.so", "libggml-base.so"}) {
            if (dlopen(name, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD)) { host_has_llama = true; break; }
        }
        if (host_has_llama) {
            std::fprintf(stderr, "[kev] CPU dispatcher requires a llama-free host\n");
            return;
        }
        const char * forced = std::getenv("KEV_CPU_VARIANT");
        const std::string name = forced ? forced : "";
        if (!name.empty() && name != "auto" && name != "x64" && name != "avx2" && name != "avx512") {
            std::fprintf(stderr, "[kev] invalid KEV_CPU_VARIANT='%s'\n", name.c_str());
            return;
        }
        const int level = cpu_level();
        // Linux default auto set tops out at AVX2: on Zen 5 the AVX-512
        // candidate adds no measurable Q8_0 throughput and flips one near-tie
        // question (119 vs 120/231), so it stays opt-in via
        // KEV_CPU_VARIANT=avx512 (still KAT-gated). Windows keeps the full
        // highest-first policy (validated 121/231 with an AVX-512 variant).
        const bool forced_variant = !name.empty() && name != "auto";
        struct Candidate { const char * name; const char * file; int level; };
        const Candidate candidates[] = {
            {"avx512", "libkev-backend-cpu-avx512.so", 2},
            {"avx2", "libkev-backend-cpu-avx2.so", 1},
            {"x64", "libkev-backend-cpu-x64.so", 0},
        };
        for (const auto & candidate : candidates) {
            if (candidate.level > level || (candidate.level > 1 && !forced_variant) ||
                (forced_variant && name != candidate.name)) continue;
            const std::string path = dir + "/" + candidate.file;
            if (!probe(dir, path)) {
                std::fprintf(stderr, "[kev] cpu variant %s rejected by isolated KAT\n", candidate.name);
                continue;
            }
            void * module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!module) continue;
            Selection s;
            s.module = module;
            s.meta = reinterpret_cast<decltype(s.meta)>(dlsym(module, "kev_backend_get_meta"));
            s.ops = reinterpret_cast<decltype(s.ops)>(dlsym(module, "kev_backend_get_ops"));
            s.create = reinterpret_cast<decltype(s.create)>(dlsym(module, "kev_backend_create"));
            s.destroy = reinterpret_cast<decltype(s.destroy)>(dlsym(module, "kev_backend_destroy"));
            s.chat = reinterpret_cast<decltype(s.chat)>(dlsym(module, "kev_backend_get_chat_data"));
            if (!s.meta || !s.ops || !s.create || !s.destroy || !s.chat) {
                dlclose(module);
                continue;
            }
            result = s;
            std::fprintf(stderr, "[kev] cpu variant %s selected (isolated KAT passed)\n", candidate.name);
            return;
        }
        std::fprintf(stderr, "[kev] no compatible KAT-verified CPU variant\n");
    });
    return result;
}
} // namespace

#endif // _WIN32

extern "C" {
KEV_BACKEND_API kev_backend_meta kev_backend_get_meta() {
    auto & s = selected();
    return s.meta ? s.meta() : kev_backend_meta{};
}
KEV_BACKEND_API kev_backend_ops kev_backend_get_ops() {
    auto & s = selected();
    return s.ops ? s.ops() : kev_backend_ops{};
}
KEV_BACKEND_API kev_backend_t * kev_backend_create() {
    auto & s = selected();
    return s.create ? s.create() : nullptr;
}
KEV_BACKEND_API void kev_backend_destroy(kev_backend_t * b) {
    auto & s = selected();
    if (s.destroy) s.destroy(b);
}
KEV_BACKEND_API int kev_backend_get_chat_data(kev_backend_t * b, int kind, char * out, size_t cap,
                                              size_t * needed, char * err, size_t err_cap) {
    auto & s = selected();
    return s.chat ? s.chat(b, kind, out, cap, needed, err, err_cap) : 1;
}
}
