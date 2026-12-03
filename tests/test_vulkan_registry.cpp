#include "../src/kev_server_backend.h"
#include "ggml-backend.h"

#include <cstdio>

int main() {
    if (!kev::protect_cpu_backend("cpu")) return 1;
    if (ggml_backend_reg_by_name("Vulkan")) {
        std::fprintf(stderr, "Vulkan registered despite runtime CPU protection\n");
        return 1;
    }
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) ? 0 : 1;
}
