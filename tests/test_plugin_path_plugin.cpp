#include "../src/kev_backend.h"

struct kev_backend {};

extern "C" {
KEV_BACKEND_API int kev_backend_probe_v1() { return KEV_TEST_PROBE_RESULT; }
KEV_BACKEND_API kev_backend_meta kev_backend_get_meta() {
    return {KEV_BACKEND_ABI_VERSION, KEV_TEST_PLUGIN_NAME, "cpu", "test", 0, sizeof(kev_backend_meta)};
}
KEV_BACKEND_API kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{};
    ops.struct_size = sizeof(ops);
    ops.destroy = &kev_backend_destroy;
    return ops;
}
KEV_BACKEND_API kev_backend_t * kev_backend_create() { return new kev_backend; }
KEV_BACKEND_API void kev_backend_destroy(kev_backend_t * p) { delete p; }
}
