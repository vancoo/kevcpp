#include "../src/kev_backend.h"

extern "C" {
KEV_BACKEND_API int kev_cpu_variant_kat() { return 0; }
KEV_BACKEND_API kev_backend_meta kev_backend_get_meta() {
    kev_backend_meta meta{};
    meta.abi_version = KEV_BACKEND_ABI_VERSION + 1;
    meta.struct_size = sizeof(meta);
    return meta;
}
KEV_BACKEND_API kev_backend_ops kev_backend_get_ops() {
    kev_backend_ops ops{};
    ops.struct_size = sizeof(ops);
    return ops;
}
KEV_BACKEND_API kev_backend_t * kev_backend_create() { return nullptr; }
KEV_BACKEND_API void kev_backend_destroy(kev_backend_t *) {}
KEV_BACKEND_API int kev_backend_get_chat_data(kev_backend_t *, int, char *, size_t, size_t *, char *, size_t) { return 1; }
}
