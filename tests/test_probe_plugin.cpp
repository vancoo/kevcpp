#include "../src/kev_backend.h"

extern "C" {
KEV_BACKEND_API int kev_backend_probe_v1() { return 0; }
KEV_BACKEND_API kev_backend_meta kev_backend_get_meta() {
    kev_backend_meta meta{};
    meta.abi_version = KEV_BACKEND_ABI_VERSION + KEV_TEST_BAD_ABI;
    return meta;
}
KEV_BACKEND_API kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{};
    ops.struct_size = KEV_TEST_SMALL_OPS ? 1 : sizeof(ops);
    return ops;
}
KEV_BACKEND_API kev_backend_t * kev_backend_create() { return nullptr; }
#if !KEV_TEST_MISSING_DESTROY
KEV_BACKEND_API void kev_backend_destroy(kev_backend_t *) {}
#endif
}
