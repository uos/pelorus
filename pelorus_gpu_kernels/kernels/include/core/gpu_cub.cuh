#pragma once

// The device-wide algorithms as `cub`: CUB on CUDA, hipCUB on HIP. A source
// that defines CUB_WRAPPED_NAMESPACE before this header gets CUB inside that
// namespace on CUDA.

#include <core/gpu_compat.cuh>

#ifdef PELORUS_GPU_HIP
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#elif defined(CUB_WRAPPED_NAMESPACE)
#include <cub/cub.cuh>
namespace cub = CUB_WRAPPED_NAMESPACE::cub;
#else
#include <cub/cub.cuh>
#endif
