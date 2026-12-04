#pragma once

#include <cuda.h>

namespace rmagine {

struct CudaDriver {
  decltype(&cuInit) init;
  decltype(&cuDeviceGet) device_get;
  decltype(&cuCtxCreate) context_create;
  decltype(&cuCtxDestroy) context_destroy;
  decltype(&cuCtxGetCurrent) context_get_current;
  decltype(&cuCtxSetCurrent) context_set_current;
  decltype(&cuCtxGetDevice) context_get_device;
  decltype(&cuCtxPushCurrent) context_push_current;
  decltype(&cuCtxGetSharedMemConfig) context_get_shared_mem_config;
  decltype(&cuCtxSetSharedMemConfig) context_set_shared_mem_config;
  decltype(&cuCtxSynchronize) context_synchronize;
};

// The CUDA driver is optional at runtime, even when CUDA kernels were built.
const CudaDriver *try_cuda_driver();
const CudaDriver &cuda_driver();

} // namespace rmagine
