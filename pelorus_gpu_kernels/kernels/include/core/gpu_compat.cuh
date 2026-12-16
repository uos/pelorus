#pragma once

// The shared sources use the CUDA runtime names. pelorus_rocm builds them with
// PELORUS_GPU_HIP defined, and this header maps those names to HIP.

#ifdef PELORUS_GPU_HIP

#include <hip/hip_runtime.h>

#define PELORUS_GPU_NAME "HIP"
#define PELORUS_GPU_TRACE_MAP_ENV "PELORUS_ROCM_TRACE_MAP"
#ifdef __HIP_DEVICE_COMPILE__
#define PELORUS_GPU_DEVICE_COMPILE 1
#endif

#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceScheduleBlockingSync hipDeviceScheduleBlockingSync
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorCudartUnloading hipErrorDeinitialized
#define cudaErrorNotReady hipErrorNotReady
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDefault hipEventDefault
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorName hipGetErrorName
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaMalloc hipMalloc
#define cudaMallocAsync hipMallocAsync
#define cudaMallocHost hipHostMalloc
#define cudaMallocManaged hipMallocManaged
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaSetDeviceFlags hipSetDeviceFlags
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// XOR shuffle within groups of 32 lanes. Width 32 keeps the reduction within
// 32 lanes on 64-wide waves too.
template <typename T> __device__ __forceinline__ T pelorus_shfl_xor(T value, int mask) {
  return __shfl_xor(value, mask, 32);
}

#else

#include <cuda_runtime.h>

#define PELORUS_GPU_NAME "CUDA"
#define PELORUS_GPU_TRACE_MAP_ENV "PELORUS_CUDA_TRACE_MAP"
#ifdef __CUDA_ARCH__
#define PELORUS_GPU_DEVICE_COMPILE 1
#endif

// XOR shuffle within a full warp of 32 lanes.
template <typename T> __device__ __forceinline__ T pelorus_shfl_xor(T value, int mask) {
  return __shfl_xor_sync(0xffffffffu, value, mask);
}

#endif
