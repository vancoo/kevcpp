#pragma once

#include "kev_backend.h"
#include "kev_plugin_loader.h"
#include <string>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>
#include <cerrno>
#endif

// Stable C ABI: plugins export int kev_backend_probe_v1(void).
enum { KEV_PROBE_READY = 0, KEV_PROBE_UNAVAILABLE = 1, KEV_PROBE_ERROR = 2 };

namespace kev {

inline bool protect_cpu_backend(const std::string & backend) {
    if (backend != "cpu" && backend != "ik" && backend != "sensenova-cpu") return true;
#ifdef _WIN32
    return _putenv_s("GGML_BACKEND_DISABLE_GPU", "1") == 0;
#else
    return setenv("GGML_BACKEND_DISABLE_GPU", "1", 1) == 0;
#endif
}

inline bool resolve_server_backend(bool cli_set, const std::string & cli,
                                   const char * env, std::string & selected,
                                   std::string * err) {
    selected = cli_set ? cli : env ? std::string(env) : "auto";
    if (err) err->clear();
    if (selected == "auto" || selected == "cpu" || selected == "ik" || selected == "sensenova-cpu" ||
        selected == "cuda" || selected == "cuda0" || selected == "vulkan" ||
        selected == "gpu" || selected == "llamacpp-gpu" ||
        selected == "sensenova-cuda" || selected == "sensenova-vulkan") return true;
    if (err) *err = "invalid backend '" + selected + "' (expected auto, cpu, cuda, vulkan, gpu, or ik)";
    return false;
}

// Called only in the re-executed child, never in the serving process.
inline int backend_probe_child(const std::string & backend) {
#ifdef _WIN32
    const std::string name = "kev-backend-" + backend + ".dll";
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    auto loaded = load_backend_plugin(name);
    HMODULE lib = loaded.module;
    if (!lib) return loaded.absent ? KEV_PROBE_UNAVAILABLE : KEV_PROBE_ERROR;
    auto symbol = [&](const char * key) -> void * { return reinterpret_cast<void *>(GetProcAddress(lib, key)); };
#else
    const std::string name = "libkev-backend-" + backend + ".so";
    auto loaded = load_backend_plugin(name);
    void * lib = loaded.module;
    if (!lib) return loaded.absent ? KEV_PROBE_UNAVAILABLE : KEV_PROBE_ERROR;
    auto symbol = [&](const char * key) -> void * { return dlsym(lib, key); };
#endif
    auto fn = reinterpret_cast<int (*)()>(symbol("kev_backend_probe_v1"));
    auto meta_fn = reinterpret_cast<kev_backend_meta (*)()>(symbol("kev_backend_get_meta"));
    auto ops_fn = reinterpret_cast<kev_backend_ops (*)()>(symbol("kev_backend_get_ops"));
    if (!fn || !meta_fn || !ops_fn || !symbol("kev_backend_create") || !symbol("kev_backend_destroy")) return KEV_PROBE_ERROR;
    const auto meta = meta_fn();
    const auto ops = ops_fn();
    if (meta.abi_version != KEV_BACKEND_ABI_VERSION || ops.struct_size < sizeof(kev_backend_ops)) return KEV_PROBE_ERROR;
    const int result = fn();
    return result >= KEV_PROBE_READY && result <= KEV_PROBE_ERROR ? result : KEV_PROBE_ERROR;
}

inline int isolated_backend_probe(const char * executable, const std::string & backend, int timeout_ms = 15000) {
#ifdef _WIN32
    wchar_t path[32768];
    const DWORD len = GetModuleFileNameW(nullptr, path, 32768);
    if (!len || len >= 32768) return KEV_PROBE_ERROR;
    std::wstring command = L"\"" + std::wstring(path, len) + L"\" --kev-internal-probe ";
    command.append(backend.begin(), backend.end());
    STARTUPINFOW si{}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(path, &command[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) return KEV_PROBE_ERROR;
    DWORD wait = WaitForSingleObject(pi.hProcess, static_cast<DWORD>(timeout_ms));
    DWORD code = 0;
    if (wait != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 255);
        WaitForSingleObject(pi.hProcess, INFINITE);
    } else if (!GetExitCodeProcess(pi.hProcess, &code)) code = 0;
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    (void) executable;
    return code >= 10 && code <= 12 ? static_cast<int>(code - 10) : KEV_PROBE_ERROR;
#else
    pid_t pid = fork();
    if (pid < 0) return KEV_PROBE_ERROR;
    if (pid == 0) {
        execlp(executable, executable, "--kev-internal-probe", backend.c_str(), static_cast<char *>(nullptr));
        _exit(255);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    int status = 0;
    for (;;) {
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno != EINTR) return KEV_PROBE_ERROR;
        if (std::chrono::steady_clock::now() >= deadline) {
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            return KEV_PROBE_ERROR;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!WIFEXITED(status)) return KEV_PROBE_ERROR;
    const int code = WEXITSTATUS(status);
    return code >= 10 && code <= 12 ? code - 10 : KEV_PROBE_ERROR;
#endif
}

inline bool select_automatic_backend(const char * executable, const std::string & architecture,
                                     bool layers_set, int layers, std::string & selected,
                                     std::string & err) {
    selected = "cpu";
    err.clear();
    if (!layers_set || layers != 0) {
        for (const char * hw : {"cuda", "vulkan"}) {
            const std::string plugin = architecture == "sensenova_loop" ? std::string("sensenova-") + hw : hw;
            const int probe = isolated_backend_probe(executable, plugin);
            if (probe == KEV_PROBE_ERROR) {
                err = plugin + " probe failed, crashed, or timed out";
                return false;
            }
            if (probe == KEV_PROBE_READY) { selected = hw; break; }
        }
    }
    if (selected == "cpu" && layers_set && layers != 0) {
        err = "--gpu-layers requires an available GPU";
        return false;
    }
    return true;
}

} // namespace kev
