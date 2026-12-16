#include <core/cuda_wait.cuh>
#include <core/cuda_driver.cuh>
#include <core/cuda_stream.cuh>

#include <core/cuda_context.cuh>
#include <core/cuda_debug.cuh>

namespace rmagine {

CudaStream::CudaStream(CudaContextPtr ctx) : m_ctx(ctx) {
  CUcontext old;
  cuda_driver().context_get_current(&old);

  ctx->use();
  RM_CUDA_CHECK(cudaStreamCreate(&m_stream));

  // restore old
  cuda_driver().context_set_current(old);
}

CudaStream::CudaStream(unsigned int flags, CudaContextPtr ctx) : m_ctx(ctx) {
  CUcontext old;
  cuda_driver().context_get_current(&old);

  ctx->use();
  RM_CUDA_CHECK(cudaStreamCreateWithFlags(&m_stream, flags));

  // restore old
  cuda_driver().context_set_current(old);
}

CudaStream::~CudaStream() { cudaStreamDestroy(m_stream); }

cudaStream_t CudaStream::handle() const { return m_stream; }

CudaContextPtr CudaStream::context() const { return m_ctx; }

void CudaStream::synchronize() {
  RM_CUDA_CHECK(pelorus_wait_stream(m_stream));
}

} // namespace rmagine
