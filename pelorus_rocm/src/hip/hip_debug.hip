#include <core/hip_debug.hpp>

#include <hip/hip_runtime.h>
#include <sstream>

void hipAssert(hipError_t code, const char *file, const char *func,
                int line) {
  if (code != hipSuccess) {
    std::stringstream ss;
    ss << "HIP Error! Name: " << hipGetErrorName(code)
       << ", Message: " << hipGetErrorString(code) << "\n";
    throw rmagine::HipException(ss.str(), file, func, line);
  }
}
