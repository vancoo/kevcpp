#include "../src/kev_server_backend.h"
#include "../src/kev_backend_factory.h"

#include <cstdio>
#include <string>

namespace kev {
std::string render_gguf_chat_template(const std::string &, const std::string &,
                                      const std::string &, const std::string &,
                                      const std::string &) { return {}; }
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--kev-internal-probe")
        return 10 + kev::backend_probe_child(argv[2]);
    if (argc != 3) return 2;
    const int probe = kev::isolated_backend_probe(argv[0], "ik", 5000);
    std::string error;
    auto plugin = kev::BackendFactory_load("ik", &error);
    const bool expect_missing = std::string(argv[2]) == "missing";
    if (probe != std::stoi(argv[1]) ||
        (expect_missing ? static_cast<bool>(plugin) || error.empty()
                        : !plugin || std::string(plugin->name()) != argv[2])) {
        std::fprintf(stderr, "probe=%d plugin=%s error=%s\n", probe,
                     plugin ? plugin->name() : "(null)", error.c_str());
        return 1;
    }
    return 0;
}
