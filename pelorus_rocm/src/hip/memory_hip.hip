#include <core/hip_debug.hpp>
#include <core/hip_stream.hpp>
#include <core/memory_hip.hpp>
#include <hip/hip_runtime.h>

namespace rmagine {

// HIP HELPER
namespace hip_util {

void *memcpyHostToDevice(void *dest, const void *src, size_t count) {
  RM_HIP_CHECK(hipMemcpy(dest, src, count, hipMemcpyHostToDevice));
  return dest;
}

void *memcpyHostToDevice(void *dest, const void *src, size_t count,
                         HipStreamPtr stream) {
  RM_HIP_CHECK(hipMemcpyAsync(dest, src, count, hipMemcpyHostToDevice,
                                stream->handle()));
  return dest;
}

void *memcpyDeviceToHost(void *dest, const void *src, size_t count) {
  RM_HIP_CHECK(hipMemcpy(dest, src, count, hipMemcpyDeviceToHost));
  return dest;
}

void *memcpyDeviceToHost(void *dest, const void *src, size_t count,
                         HipStreamPtr stream) {
  RM_HIP_CHECK(hipMemcpyAsync(dest, src, count, hipMemcpyDeviceToHost,
                                stream->handle()));
  return dest;
}

void *memcpyDeviceToDevice(void *dest, const void *src, size_t count) {
  RM_HIP_CHECK(hipMemcpy(dest, src, count, hipMemcpyDeviceToDevice));
  return dest;
}

void *memcpyDeviceToDevice(void *dest, const void *src, size_t count,
                           HipStreamPtr stream) {
  RM_HIP_CHECK(hipMemcpyAsync(dest, src, count, hipMemcpyDeviceToDevice,
                                stream->handle()));
  return dest;
}

void *memcpyHostToHost(void *dest, const void *src, size_t count) {
  RM_HIP_CHECK(hipMemcpy(dest, src, count, hipMemcpyHostToHost));
  return dest;
}

void *memcpyHostToHost(void *dest, const void *src, size_t count,
                       HipStreamPtr stream) {
  RM_HIP_CHECK(hipMemcpyAsync(dest, src, count, hipMemcpyHostToHost,
                                stream->handle()));
  return dest;
}

void **malloc(void **ptr, size_t count) {
  RM_HIP_CHECK(hipMalloc(ptr, count));
  return ptr;
}

void **mallocHost(void **ptr, size_t count) {
  RM_HIP_CHECK(hipHostMalloc(ptr, count));
  return ptr;
}

void **mallocManaged(void **ptr, size_t count) {
  RM_HIP_CHECK(hipMallocManaged(ptr, count));
  return ptr;
}

void *free(void *ptr) {
  if (ptr) {
    RM_HIP_CHECK(hipFree(ptr));
  }
  return ptr;
}

void *freeHost(void *ptr) {
  if (ptr) {
    RM_HIP_CHECK(hipHostFree(ptr));
  }
  return ptr;
}

} // namespace hip_util

} // namespace rmagine
