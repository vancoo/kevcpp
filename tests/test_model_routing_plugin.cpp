#include "../src/kev_backend.h"

#include <cstdlib>
#include <fstream>
#include <iomanip>

struct kev_backend {};

static void event(const char * action, const kev_backend_params * p = nullptr) {
    const char * path = std::getenv("KEV_ROUTING_TEST_LOG");
    if (!path) return;
    std::ofstream log(path, std::ios::app);
    log << action << ' ' << KEV_ROUTING_PLUGIN_NAME;
    if (p) {
        log << ' ' << std::quoted(p->model_path) << ' ' << p->kv_budget_bytes
            << ' ' << p->kv_budget_auto << ' ' << p->moe_offload
            << ' ' << p->n_gpu_layers << ' ' << p->n_ctx
            << ' ' << p->n_batch << ' ' << p->n_ubatch;
    }
    log << '\n';
}

static int init(kev_backend_t *, const kev_backend_params * p, char * err, size_t cap) {
    event("init", p);
    if (std::getenv("KEV_ROUTING_TEST_FAIL_INIT")) {
        if (cap) {
            const char message[] = "synthetic init failure";
            size_t i = 0;
            for (; i + 1 < cap && message[i]; ++i) err[i] = message[i];
            err[i] = '\0';
        }
        return 1;
    }
    return 0;
}

extern "C" kev_backend_meta kev_backend_get_meta() {
    return {KEV_BACKEND_ABI_VERSION, KEV_ROUTING_PLUGIN_NAME, "test", "test",
            KEV_BACKEND_CAP_KV_BUDGET, sizeof(kev_backend_meta)};
}
extern "C" kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{};
    ops.struct_size = sizeof(ops);
    ops.init = init;
    ops.destroy = &kev_backend_destroy;
    return ops;
}
extern "C" kev_backend_t * kev_backend_create() { event("create"); return new kev_backend; }
extern "C" void kev_backend_destroy(kev_backend_t * b) { event("destroy"); delete b; }
