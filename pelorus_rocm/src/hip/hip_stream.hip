#include <core/hip_stream.hpp>
#include <core/cuda_wait.cuh>

#include <core/hip_context.hpp>
#include <core/hip_debug.hpp>

namespace rmagine {

HipStream::HipStream(HipContextPtr ctx) : m_ctx(ctx) {
  ctx->use();
  RM_HIP_CHECK(hipStreamCreate(&m_stream));
}

HipStream::HipStream(unsigned int flags, HipContextPtr ctx) : m_ctx(ctx) {
  ctx->use();
  RM_HIP_CHECK(hipStreamCreateWithFlags(&m_stream, flags));
}

HipStream::~HipStream() { (void)hipStreamDestroy(m_stream); }

hipStream_t HipStream::handle() const { return m_stream; }

HipContextPtr HipStream::context() const { return m_ctx; }

void HipStream::synchronize() {
  RM_HIP_CHECK(pelorus_wait_stream(m_stream));
}

} // namespace rmagine
