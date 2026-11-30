#include "../src/kev_backend_factory.h"

#include <cstdio>
#include <string>

// Rendering is not involved in factory dispatch.
namespace kev {
std::string render_gguf_chat_template(const std::string &, const std::string &,
                                      const std::string &, const std::string &,
                                      const std::string &) { return {}; }
}

int main(int argc, char ** argv) {
    std::string err = "stale";
    auto ik = kev::BackendFactory_load("ik", &err);
    if (argc > 1 && std::string(argv[1]) == "missing") {
        if (ik || err.find("failed to load backend plugin 'kev-backend-ik'") == std::string::npos) {
            std::fprintf(stderr, "missing ik plugin error incorrect: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    if (!ik || !err.empty() || std::string(ik->name()) != "ik-test") {
        std::fprintf(stderr, "ik plugin dispatch failed: %s\n", err.c_str());
        return 1;
    }
    ik.reset();

    auto unknown = kev::BackendFactory_load("not-a-backend", &err);
    if (unknown || err.find("unknown backend") == std::string::npos ||
        err.find("'ik'") == std::string::npos) {
        std::fprintf(stderr, "unknown backend error incorrect: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
