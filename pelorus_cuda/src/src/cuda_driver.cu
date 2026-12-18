#include <core/cuda_driver.cuh>
#include <dlfcn.h>
#include <stdexcept>

namespace rmagine {
namespace {

#define CUDA_SYMBOL_NAME(symbol) #symbol

CudaDriver load_cuda_driver() {
  void *library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!library)
    return {};

  CudaDriver driver{};
  // Expand the versioned CUDA header alias before using it as a symbol name.
#define LOAD(member, symbol)                                                                       \
  driver.member =                                                                                  \
      reinterpret_cast<decltype(driver.member)>(dlsym(library, CUDA_SYMBOL_NAME(symbol)));         \
  if (!driver.member) {                                                                            \
    dlclose(library);                                                                              \
    return {};                                                                                     \
  }

  LOAD(init, cuInit)
  LOAD(device_get, cuDeviceGet)
  LOAD(context_create, cuCtxCreate)
  LOAD(context_destroy, cuCtxDestroy)
  LOAD(context_get_current, cuCtxGetCurrent)
  LOAD(context_set_current, cuCtxSetCurrent)
  LOAD(context_get_device, cuCtxGetDevice)
  LOAD(context_push_current, cuCtxPushCurrent)
  LOAD(context_get_shared_mem_config, cuCtxGetSharedMemConfig)
  LOAD(context_set_shared_mem_config, cuCtxSetSharedMemConfig)
  LOAD(context_synchronize, cuCtxSynchronize)

#undef LOAD
  // Keep the driver loaded through the CUDA runtime's process teardown.
  return driver;
}

#undef CUDA_SYMBOL_NAME

} // namespace

const CudaDriver *try_cuda_driver() {
  static const CudaDriver driver = load_cuda_driver();
  return driver.init ? &driver : nullptr;
}

const CudaDriver &cuda_driver() {
  const auto *driver = try_cuda_driver();
  if (!driver)
    throw std::runtime_error("CUDA driver is unavailable");
  return *driver;
}

} // namespace rmagine
