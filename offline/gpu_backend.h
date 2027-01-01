#pragma once
// Runtime bridge for the upstream CUDA baker. The rendering math and storage
// layout are shared by NVCC and HIP; no CUDA SDK is needed with hipcc.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GP(name) hip##name
#define GP_MAKE(name) make_hip##name
#define GPU_BACKEND_NAME "HIP"
using GpuDeviceProp = hipDeviceProp_t;
#else
#include <cuda_runtime.h>
#define GP(name) cuda##name
#define GP_MAKE(name) make_cuda##name
#define GPU_BACKEND_NAME "CUDA"
using GpuDeviceProp = cudaDeviceProp;
#endif

// The original estimators reduce contiguous groups of 32 logical lanes.
// HIP must retain this width even when a device uses wave64.
__device__ __forceinline__ float shuffleDown32(float x, unsigned shift) {
#if defined(__HIPCC__)
    return __shfl_down(x, shift, 32);
#else
    return __shfl_down_sync(0xffffffff, x, shift, 32);
#endif
}
__device__ __forceinline__ float shuffle32(float x, int lane) {
#if defined(__HIPCC__)
    return __shfl(x, lane, 32);
#else
    return __shfl_sync(0xffffffff, x, lane, 32);
#endif
}
