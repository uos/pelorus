#ifndef RMAGINE_UTIL_HIP_DEFINITIONS_H
#define RMAGINE_UTIL_HIP_DEFINITIONS_H

#include <memory>

namespace rmagine {

class HipContext;
class HipStream;

using HipContextPtr = std::shared_ptr<HipContext>;
using HipStreamPtr = std::shared_ptr<HipStream>;

using HipContextWPtr = std::weak_ptr<HipContext>;
using HipStreamWPtr = std::weak_ptr<HipStream>;

} // namespace rmagine

#endif // RMAGINE_UTIL_HIP_DEFINITIONS_H
