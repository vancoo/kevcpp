#pragma once

#include "kev_server_backend.h"
#include <cuda_runtime_api.h>
#include <cstdio>

inline int kev_cuda_enumerate(char * err, size_t cap) {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) return KEV_PROBE_UNAVAILABLE;
    if (status != cudaSuccess || count < 0) {
        if (err && cap) std::snprintf(err, cap, "CUDA device enumeration failed: %s", cudaGetErrorString(status));
        return KEV_PROBE_ERROR;
    }
    return KEV_PROBE_READY;
}
