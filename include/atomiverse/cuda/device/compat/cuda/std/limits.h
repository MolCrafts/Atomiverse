#pragma once

#ifdef ATV_GPU_HIP
#include <limits>

namespace cuda::std {
using ::std::numeric_limits;
}
#else
#include <cuda/std/limits>
#endif
