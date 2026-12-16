#pragma once

#include <core/hip_stream.hpp>
#include <stdexcept>

// The current HIP device is per host thread. Streams are shared with the ROS
// processing workers, so every C ABI entry point that uses a stream makes the
// stream's device current before calling the HIP runtime, and restores the
// previous device afterwards.
class StreamContextGuard {
public:
  explicit StreamContextGuard(rmagine::HipStream *stream) {
    if (stream == nullptr) {
      throw std::invalid_argument("HIP stream is null");
    }
    if (hipGetDevice(&previous_) != hipSuccess) {
      throw std::runtime_error("failed to get the current HIP device");
    }
    const int device = stream->context()->getDeviceId();
    if (device != previous_ && hipSetDevice(device) != hipSuccess) {
      throw std::runtime_error("failed to activate the HIP stream's device");
    }
  }

  ~StreamContextGuard() {
    // There is no useful recovery at this FFI boundary if restoration fails.
    // Do not throw from a destructor.
    int current = -1;
    if (hipGetDevice(&current) == hipSuccess && current != previous_) {
      (void)hipSetDevice(previous_);
    }
  }

  StreamContextGuard(const StreamContextGuard &) = delete;
  StreamContextGuard &operator=(const StreamContextGuard &) = delete;

private:
  int previous_ = 0;
};
