#pragma once

#ifdef ATV_GPU_HIP
#include <array>

namespace cuda::std {
using ::std::array;
}
#else
#include <cuda/std/array>
#endif
