#include <mutex>
#include <core/cuda_context.cuh>
#include <core/cuda_driver.cuh>
#include <cstring>
#include <iostream>

#include <core/cuda_stream.cuh>
#include <pelorus_gpu.h>

namespace rmagine {

static bool cuda_initialize() {
  const auto *driver = try_cuda_driver();
  return driver && driver->init(0) == CUDA_SUCCESS;
}

extern "C" bool cuda_is_available() {
  const auto *driver = try_cuda_driver();
  CUdevice device;
  return driver && driver->init(0) == CUDA_SUCCESS &&
         driver->device_get(&device, 0) == CUDA_SUCCESS;
}

extern "C" CudaVersion get_cuda_versions() {
    CudaVersion v{};
    if (!cuda_initialize()) {
      return v;
    }
    cudaDriverGetVersion(&v.driver);
    cudaRuntimeGetVersion(&v.runtime);
    return v;
}

extern "C" bool get_cuda_device_name(char* out, size_t out_len) {
    if (out == nullptr || out_len == 0) {
        return false;
    }
    out[0] = '\0';
    if (!cuda_initialize()) {
      return false;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
      device = 0;
    }

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
      return false;
    }

    std::strncpy(out, prop.name, out_len - 1);
    out[out_len - 1] = '\0';
    return true;
}

CudaContext::CudaContext(int device_id) {
  const auto &driver = cuda_driver();
  if (driver.init(0) != CUDA_SUCCESS)
    throw std::runtime_error("failed to initialize CUDA driver");

  // By default CUDA waits for the GPU by spinning a CPU core for the whole
  // wait. Blocking sync sleeps until the GPU signals, which keeps the CPU free
  // while work is offloaded. Runtime calls can also run on the device's
  // primary context, so it gets the same flag.
  static std::once_flag primary_blocking_sync;
  std::call_once(primary_blocking_sync, [device_id] {
    if (cudaSetDevice(device_id) == cudaSuccess)
      (void)cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  });
#if CUDA_VERSION >= 13000
  const auto result = driver.context_create(
      &m_context, nullptr, CU_CTX_SCHED_BLOCKING_SYNC, device_id);
#else
  const auto result =
      driver.context_create(&m_context, CU_CTX_SCHED_BLOCKING_SYNC, device_id);
#endif
  if (result != CUDA_SUCCESS)
    throw std::runtime_error("failed to create CUDA context");
}

CudaContext::CudaContext(CUcontext ctx) : m_context(ctx) {}

CudaContext::~CudaContext() { cuda_driver().context_destroy(m_context); }

int CudaContext::getDeviceId() const {
  CUcontext old;
  cuda_driver().context_get_current(&old);
  cuda_driver().context_set_current(m_context);

  int device_id = -1;
  cuda_driver().context_get_device(&device_id);

  // restore old context
  cuda_driver().context_set_current(old);
  return device_id;
}

cudaDeviceProp CudaContext::getDeviceInfo() const {
  return cuda::getDeviceInfo(getDeviceId());
}

void CudaContext::use() { cuda_driver().context_set_current(m_context); }

void CudaContext::enqueue() { cuda_driver().context_push_current(m_context); }

bool CudaContext::isActive() const {
  CUcontext old;
  cuda_driver().context_get_current(&old);
  return (old == m_context);
}

CudaStreamPtr CudaContext::createStream(unsigned int flags) const {
  CUcontext old;
  cuda_driver().context_get_current(&old);
  cuda_driver().context_set_current(m_context);

  CudaStreamPtr ret = std::make_shared<CudaStream>(flags);

  // restore old
  cuda_driver().context_set_current(old);
  return ret;
}

void CudaContext::setSharedMemBankSize(unsigned int bytes) {
  CUcontext old;
  cuda_driver().context_get_current(&old);
  cuda_driver().context_set_current(m_context);

  CUresult status;

  if (bytes == 4) {
    status = cuda_driver().context_set_shared_mem_config(CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE);
  } else if (bytes == 8) {
    status = cuda_driver().context_set_shared_mem_config(CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE);
  }

  if (status != CUDA_SUCCESS) {
    std::cout << "WARNING: Could not set SMEM Size to " << bytes << std::endl;
  }

  // restore old
  cuda_driver().context_set_current(old);
}

unsigned int CudaContext::getSharedMemBankSize() const {
  CUcontext old;
  cuda_driver().context_get_current(&old);
  cuda_driver().context_set_current(m_context);
  CUsharedconfig config;
  cuda_driver().context_get_shared_mem_config(&config);

  unsigned int bytes = 4;

  if (config == CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE) {
    bytes = 4;
  } else if (config == CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE) {
    bytes = 8;
  }

  cuda_driver().context_set_current(old);

  return bytes;
}

void CudaContext::synchronize() {
  CUcontext old;
  cuda_driver().context_get_current(&old);
  cuda_driver().context_set_current(m_context);

  cuda_driver().context_synchronize();

  cuda_driver().context_set_current(old);
}

CUcontext CudaContext::ref() { return m_context; }

std::ostream &operator<<(std::ostream &os, const CudaContext &ctx) {

  cudaDeviceProp info = ctx.getDeviceInfo();
  int device = ctx.getDeviceId();

  os << "[CudaContext]\n";
  os << "- Device: " << info.name << "\n";
  os << "- SMemSize: " << ctx.getSharedMemBankSize() << "B\n";
  os << "- Active: " << (ctx.isActive() ? "true" : "false") << "\n";

  return os;
}

CudaContextPtr cuda_current_context() {
  static CudaContextPtr cuda_def_ctx(new CudaContext(0));
  return cuda_def_ctx;
}

} // namespace rmagine
