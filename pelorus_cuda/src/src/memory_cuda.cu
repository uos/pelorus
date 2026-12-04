#include <core/cuda_debug.cuh>
#include <core/cuda_stream.cuh>
#include <core/memory_cuda.cuh>
#include <cuda_runtime.h>

namespace rmagine {

// CUDA HELPER
namespace cuda {

void *memcpyHostToDevice(void *dest, const void *src, size_t count) {
  RM_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyHostToDevice));
  return dest;
}

void *memcpyHostToDevice(void *dest, const void *src, size_t count,
                         CudaStreamPtr stream) {
  RM_CUDA_CHECK(cudaMemcpyAsync(dest, src, count, cudaMemcpyHostToDevice,
                                stream->handle()));
  return dest;
}

void *memcpyDeviceToHost(void *dest, const void *src, size_t count) {
  RM_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyDeviceToHost));
  return dest;
}

void *memcpyDeviceToHost(void *dest, const void *src, size_t count,
                         CudaStreamPtr stream) {
  RM_CUDA_CHECK(cudaMemcpyAsync(dest, src, count, cudaMemcpyDeviceToHost,
                                stream->handle()));
  return dest;
}

void *memcpyDeviceToDevice(void *dest, const void *src, size_t count) {
  RM_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyDeviceToDevice));
  return dest;
}

void *memcpyDeviceToDevice(void *dest, const void *src, size_t count,
                           CudaStreamPtr stream) {
  RM_CUDA_CHECK(cudaMemcpyAsync(dest, src, count, cudaMemcpyDeviceToDevice,
                                stream->handle()));
  return dest;
}

void *memcpyHostToHost(void *dest, const void *src, size_t count) {
  RM_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyHostToHost));
  return dest;
}

void *memcpyHostToHost(void *dest, const void *src, size_t count,
                       CudaStreamPtr stream) {
  RM_CUDA_CHECK(cudaMemcpyAsync(dest, src, count, cudaMemcpyHostToHost,
                                stream->handle()));
  return dest;
}

void **malloc(void **ptr, size_t count) {
  RM_CUDA_CHECK(cudaMalloc(ptr, count));
  return ptr;
}

void **mallocHost(void **ptr, size_t count) {
  RM_CUDA_CHECK(cudaMallocHost(ptr, count));
  return ptr;
}

void **mallocManaged(void **ptr, size_t count) {
  RM_CUDA_CHECK(cudaMallocManaged(ptr, count));
  return ptr;
}

void *free(void *ptr) {
  if (ptr) {
    RM_CUDA_CHECK(cudaFree(ptr));
  }
  return ptr;
}

void *freeHost(void *ptr) {
  if (ptr) {
    RM_CUDA_CHECK(cudaFreeHost(ptr));
  }
  return ptr;
}

} // namespace cuda

} // namespace rmagine
