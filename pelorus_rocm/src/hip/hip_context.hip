#include <core/hip_context.hpp>
#include <core/hip_debug.hpp>
#include <core/hip_stream.hpp>
#include <cstring>
#include <iostream>
#include <mutex>
#include <pelorus_gpu.h>

namespace rmagine {

extern "C" RocmVersion rocm_get_versions() {
  RocmVersion v{};
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    return v;
  }
  (void)hipDriverGetVersion(&v.driver);
  (void)hipRuntimeGetVersion(&v.runtime);
  return v;
}

extern "C" bool rocm_get_device_name(char *out, size_t out_len) {
  if (out == nullptr || out_len == 0) {
    return false;
  }
  out[0] = '\0';
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return false;
  }
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
    return false;
  }
  std::strncpy(out, prop.name, out_len - 1);
  out[out_len - 1] = '\0';
  return true;
}

extern "C" bool rocm_is_available() {
  int count = 0;
  return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

HipContext::HipContext(int device_id) : m_device(device_id) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || device_id >= count)
    throw std::runtime_error("HIP device is unavailable");
}

int HipContext::getDeviceId() const { return m_device; }

hipDeviceProp_t HipContext::getDeviceInfo() const { return hip_util::getDeviceInfo(m_device); }

void HipContext::use() const {
  // By default HIP waits for the GPU by spinning a CPU core for the whole
  // wait. Blocking sync spins briefly, then sleeps until the GPU signals, which
  // keeps the CPU free while work is offloaded. The runtime reads the flag
  // when a queue first runs work, and every stream comes through here first.
  static std::once_flag blocking_sync;
  std::call_once(blocking_sync,
                 [] { RM_HIP_CHECK(hipSetDeviceFlags(hipDeviceScheduleBlockingSync)); });
  RM_HIP_CHECK(hipSetDevice(m_device));
}

bool HipContext::isActive() const {
  int device = -1;
  return hipGetDevice(&device) == hipSuccess && device == m_device;
}

HipStreamPtr HipContext::createStream(unsigned int flags) const {
  return std::make_shared<HipStream>(flags, std::make_shared<HipContext>(m_device));
}

void HipContext::synchronize() const {
  use();
  RM_HIP_CHECK(hipDeviceSynchronize());
}

std::ostream &operator<<(std::ostream &os, const HipContext &ctx) {
  hipDeviceProp_t info = ctx.getDeviceInfo();
  os << "[HipContext]\n";
  os << "- Device: " << info.name << " (" << info.gcnArchName << ")\n";
  os << "- Active: " << (ctx.isActive() ? "true" : "false") << "\n";
  return os;
}

HipContextPtr hip_current_context() {
  static HipContextPtr hip_def_ctx(new HipContext(0));
  return hip_def_ctx;
}

} // namespace rmagine
