#include "../src/kev_server_backend.h"

#include <cstdio>
#include <string>

static bool check(bool cli_set, const char * cli, const char * env,
                  const char * expected, bool ok, const char * error) {
    std::string selected = "stale", err = "stale";
    const bool result = kev::resolve_server_backend(cli_set, cli, env, selected, &err);
    if (result != ok || selected != expected ||
        (ok ? !err.empty() : err.find(error) == std::string::npos)) {
        std::fprintf(stderr, "unexpected result: cli=%s env=%s selected=%s error=%s\n",
                     cli, env ? env : "(unset)", selected.c_str(), err.c_str());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--kev-internal-probe") {
        const std::string name = argv[2];
        if (name == "crash") std::abort();
        if (name == "timeout") { std::this_thread::sleep_for(std::chrono::seconds(10)); return 10; }
        if (name == "ready") return 10;
        if (name == "unavailable") return 11;
        if (name == "cuda" || name == "vulkan" || name == "sensenova-cuda" || name == "sensenova-vulkan") {
            const char * expected = std::getenv("KEV_TEST_PROBE_ARCH");
            if (!expected || (name.find("sensenova-") == 0) != (std::string(expected) == "sensenova_loop")) return 12;
            const char * result = std::getenv(name.find("cuda") != std::string::npos ? "KEV_TEST_CUDA" : "KEV_TEST_VULKAN");
            return 10 + (result ? std::atoi(result) : KEV_PROBE_ERROR);
        }
        return 10 + kev::backend_probe_child(name);
    }
    bool ok = true;
    ok &= check(false, "", nullptr, "auto", true, "");
    ok &= check(false, "", "auto", "auto", true, "");
    ok &= check(false, "", "cpu", "cpu", true, "");
    ok &= check(false, "", "ik", "ik", true, "");
    ok &= check(true, "cpu", "vulkan", "cpu", true, "");
    ok &= check(true, "ik", "invalid", "ik", true, "");
    ok &= check(true, "auto", "cpu", "auto", true, "");
    ok &= check(true, "", "cpu", "", false, "invalid backend");
    ok &= check(false, "", "", "", false, "invalid backend");
    ok &= check(false, "", "invalid", "invalid", false, "invalid backend");
    for (const char * gpu : {"cuda", "cuda0", "vulkan", "gpu", "llamacpp-gpu",
                             "sensenova-cuda", "sensenova-vulkan"}) {
        ok &= check(false, "", gpu, gpu, true, "");
        ok &= check(true, gpu, "cpu", gpu, true, "");
    }
    std::string alias = "cpu", err = "stale";
    ok &= kev::resolve_server_backend(true, alias, "invalid", alias, &err) && alias == "cpu" && err.empty();
    ok &= kev::isolated_backend_probe(argv[0], "nonexistent-test-backend", 1000) == KEV_PROBE_UNAVAILABLE;
    ok &= kev::isolated_backend_probe(argv[0], "ready", 1000) == KEV_PROBE_READY;
    ok &= kev::isolated_backend_probe(argv[0], "unavailable", 1000) == KEV_PROBE_UNAVAILABLE;
    ok &= kev::isolated_backend_probe(argv[0], "cpu", 1000) == KEV_PROBE_ERROR;
    ok &= kev::isolated_backend_probe(argv[0], "probe-valid", 1000) == KEV_PROBE_READY;
    ok &= kev::isolated_backend_probe(argv[0], "probe-missing", 1000) == KEV_PROBE_ERROR;
    ok &= kev::isolated_backend_probe(argv[0], "probe-badabi", 1000) == KEV_PROBE_ERROR;
    ok &= kev::isolated_backend_probe(argv[0], "probe-smallops", 1000) == KEV_PROBE_ERROR;
    ok &= kev::isolated_backend_probe(argv[0], "crash", 1000) == KEV_PROBE_ERROR;
    ok &= kev::isolated_backend_probe(argv[0], "timeout", 100) == KEV_PROBE_ERROR;
    auto set_env = [](const char * name, const char * value) {
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1);
#endif
    };
    auto automatic = [&](const char * arch, const char * cuda, const char * vulkan,
                         bool layers_set, int layers, bool success, const char * expected) {
        set_env("KEV_TEST_PROBE_ARCH", arch);
        set_env("KEV_TEST_CUDA", cuda);
        set_env("KEV_TEST_VULKAN", vulkan);
        std::string selected, error;
        const bool result = kev::select_automatic_backend(argv[0], arch, layers_set, layers, selected, error);
        return result == success && (success ? selected == expected : error.find(expected) != std::string::npos);
    };
    for (const char * arch : {"llama", "sensenova_loop"}) {
        ok &= automatic(arch, "0", "2", false, 0, true, "cuda");
        ok &= automatic(arch, "1", "0", false, 0, true, "vulkan");
        ok &= automatic(arch, "1", "1", false, 0, true, "cpu");
        ok &= automatic(arch, "2", "0", false, 0, false, "probe failed");
        ok &= automatic(arch, "1", "2", false, 0, false, "probe failed");
        ok &= automatic(arch, "2", "2", true, 0, true, "cpu");
        ok &= automatic(arch, "1", "1", true, 3, false, "requires an available GPU");
        ok &= automatic(arch, "1", "0", true, -1, true, "vulkan");
    }
    for (const char * backend : {"cpu", "ik", "sensenova-cpu", "cuda", "vulkan"}) {
#ifdef _WIN32
        _putenv_s("GGML_BACKEND_DISABLE_GPU", "");
#else
        unsetenv("GGML_BACKEND_DISABLE_GPU");
#endif
        ok &= kev::protect_cpu_backend(backend);
#ifdef _WIN32
        wchar_t value[8]{};
        const bool disabled = GetEnvironmentVariableW(L"GGML_BACKEND_DISABLE_GPU", value, 8) == 1 && value[0] == L'1';
        const char * crt_value = std::getenv("GGML_BACKEND_DISABLE_GPU");
        ok &= (crt_value && std::string(crt_value) == "1") == disabled;
#else
        const char * value = std::getenv("GGML_BACKEND_DISABLE_GPU");
        const bool disabled = value && std::string(value) == "1";
#endif
        ok &= disabled == (std::string(backend) == "cpu" || std::string(backend) == "ik" || std::string(backend) == "sensenova-cpu");
    }
    return ok ? 0 : 1;
}
