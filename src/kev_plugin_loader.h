#pragma once

#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#ifdef __linux__
#include <sys/stat.h>
#include <unistd.h>
#endif
#endif

namespace kev {

struct PluginLoadResult {
#ifdef _WIN32
    HMODULE module = nullptr;
#else
    void * module = nullptr;
#endif
    bool absent = false;
    std::string error;
};

inline PluginLoadResult load_backend_plugin(const std::string & name) {
    PluginLoadResult result;
#ifdef _WIN32
    const std::wstring wide_name(name.begin(), name.end());
    std::vector<wchar_t> path(32768);
    const DWORD len = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (len && len < path.size()) {
        std::wstring local(path.data(), len);
        const auto slash = local.find_last_of(L"\\/");
        if (slash != std::wstring::npos) {
            local.resize(slash + 1);
            local += wide_name;
            if (GetFileAttributesW(local.c_str()) != INVALID_FILE_ATTRIBUTES) {
                result.module = LoadLibraryW(local.c_str());
                if (!result.module) result.error = "LoadLibraryW failed (Windows error " + std::to_string(GetLastError()) + ")";
                return result;
            }
            const DWORD code = GetLastError();
            if (code != ERROR_FILE_NOT_FOUND && code != ERROR_PATH_NOT_FOUND) {
                result.error = "plugin path lookup failed (Windows error " + std::to_string(code) + ")";
                return result;
            }
        }
    }
    result.module = LoadLibraryW(wide_name.c_str());
    if (!result.module) {
        const DWORD code = GetLastError();
        const DWORD found = SearchPathW(nullptr, wide_name.c_str(), nullptr, static_cast<DWORD>(path.size()), path.data(), nullptr);
        result.absent = code == ERROR_MOD_NOT_FOUND && found == 0 && GetLastError() == ERROR_FILE_NOT_FOUND;
        result.error = "LoadLibraryW failed (Windows error " + std::to_string(code) + ")";
    }
#else
#ifdef __linux__
    std::vector<char> path(256);
    for (;;) {
        const ssize_t len = readlink("/proc/self/exe", path.data(), path.size());
        if (len < 0) break;
        if (static_cast<size_t>(len) == path.size()) { path.resize(path.size() * 2); continue; }
        std::string local(path.data(), static_cast<size_t>(len));
        const auto slash = local.find_last_of('/');
        if (slash == std::string::npos) break;
        local.resize(slash + 1);
        local += name;
        struct stat info{};
        if (lstat(local.c_str(), &info) == 0) {
            result.module = dlopen(local.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!result.module) { const char * error = dlerror(); result.error = error ? error : "dlopen failed"; }
            return result;
        }
        if (errno != ENOENT && errno != ENOTDIR) {
            result.error = "plugin path lookup failed: " + std::string(std::strerror(errno));
            return result;
        }
        break;
    }
#endif
    result.module = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!result.module) {
        const char * error = dlerror();
        result.error = error ? error : "dlopen failed";
        const std::string absent = name + ": cannot open shared object file";
        result.absent = result.error.compare(0, absent.size(), absent) == 0;
    }
#endif
    return result;
}

} // namespace kev
