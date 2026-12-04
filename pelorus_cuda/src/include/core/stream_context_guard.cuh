#pragma once

#include <core/cuda_driver.cuh>
#include <core/cuda_stream.cuh>
#include <stdexcept>

// CUDA contexts are current per host thread. Streams are shared with the ROS
// processing workers, so every C ABI entry point that uses a stream must make
// the stream's owning context current before calling the CUDA runtime. Without
// this, a worker can pass a valid stream handle to a thread with no current
// context, which the CUDA runtime may report as an invalid handle or crash.
class StreamContextGuard {
public:
  explicit StreamContextGuard(rmagine::CudaStream *stream) {
    if (stream == nullptr) {
      throw std::invalid_argument("CUDA stream is null");
    }

    CUresult status = rmagine::cuda_driver().context_get_current(&previous_);
    if (status != CUDA_SUCCESS) {
      throw std::runtime_error("failed to get current CUDA context");
    }

    status =
        rmagine::cuda_driver().context_set_current(stream->context()->ref());
    if (status != CUDA_SUCCESS) {
      throw std::runtime_error("failed to activate CUDA stream context");
    }
  }

  ~StreamContextGuard() {
    // There is no useful recovery at this FFI boundary if restoration fails.
    // Do not throw from a destructor.
    rmagine::cuda_driver().context_set_current(previous_);
  }

  StreamContextGuard(const StreamContextGuard &) = delete;
  StreamContextGuard &operator=(const StreamContextGuard &) = delete;

private:
  CUcontext previous_ = nullptr;
};
