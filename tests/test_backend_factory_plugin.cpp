#include "../src/kev_backend.h"

struct kev_backend {};

extern "C" kev_backend_meta kev_backend_get_meta() {
    return {KEV_BACKEND_ABI_VERSION, "ik-test", "cpu", "test", 0, sizeof(kev_backend_meta)};
}

extern "C" kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{};
    ops.struct_size = sizeof(ops);
    ops.destroy = &kev_backend_destroy;
    return ops;
}

extern "C" kev_backend_t * kev_backend_create() { return new kev_backend; }
extern "C" void kev_backend_destroy(kev_backend_t * b) { delete b; }
