#pragma once
enum cudaError_t { cudaSuccess = 0, cudaErrorNoDevice = 100, cudaErrorInsufficientDriver = 35, cudaErrorUnknown = 999 };
cudaError_t cudaGetDeviceCount(int * count);
const char * cudaGetErrorString(cudaError_t error);
