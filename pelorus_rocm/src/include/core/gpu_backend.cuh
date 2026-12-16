#pragma once

// The stream and context of pelorus_rocm under the names the shared sources
// use.

#include <core/hip_context.hpp>
#include <core/hip_debug.hpp>
#include <core/hip_stream.hpp>
#include <core/stream_context_guard.hpp>

#define RM_CUDA_CHECK RM_HIP_CHECK

namespace rmagine {
using CudaStream = HipStream;
inline HipContextPtr cuda_current_context() { return hip_current_context(); }
} // namespace rmagine
