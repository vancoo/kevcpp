#include "../src/kev_cuda_probe.h"
#include <cstring>

static cudaError_t result;
static int device_count;
cudaError_t cudaGetDeviceCount(int * count) { *count = device_count; return result; }
const char * cudaGetErrorString(cudaError_t) { return "simulated CUDA error"; }

int main() {
    char error[128] = {};
    result = cudaSuccess; device_count = 2;
    if (kev_cuda_enumerate(error, sizeof(error)) != KEV_PROBE_READY) return 1;
    device_count = 0;
    if (kev_cuda_enumerate(error, sizeof(error)) != KEV_PROBE_UNAVAILABLE) return 2;
    result = cudaErrorNoDevice;
    if (kev_cuda_enumerate(error, sizeof(error)) != KEV_PROBE_UNAVAILABLE) return 3;
    result = cudaErrorInsufficientDriver;
    if (kev_cuda_enumerate(error, sizeof(error)) != KEV_PROBE_ERROR || !std::strstr(error, "simulated CUDA error")) return 4;
    result = cudaErrorUnknown;
    if (kev_cuda_enumerate(nullptr, 0) != KEV_PROBE_ERROR) return 5;
    result = cudaSuccess; device_count = -1;
    return kev_cuda_enumerate(nullptr, 0) == KEV_PROBE_ERROR ? 0 : 6;
}
