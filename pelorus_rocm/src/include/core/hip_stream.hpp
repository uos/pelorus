#ifndef RMAGINE_UTIL_HIP_STREAM_HPP
#define RMAGINE_UTIL_HIP_STREAM_HPP

#include <hip/hip_runtime.h>
#include <memory>

#include <core/hip_context.hpp>
#include <core/hip_definitions.hpp>

namespace rmagine {

class HipStream : std::enable_shared_from_this<HipStream> {
public:
  HipStream(HipContextPtr ctx = hip_current_context());
  HipStream(unsigned int flags, HipContextPtr ctx = hip_current_context());
  ~HipStream();

  hipStream_t handle() const;
  HipContextPtr context() const;
  void synchronize();

private:
  hipStream_t m_stream = NULL;
  // weak connection to context
  HipContextPtr m_ctx;
};

} // namespace rmagine

#endif // RMAGINE_UTIL_HIP_STREAM_HPP
