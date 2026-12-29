#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/warp/warp_reduce.hpp>

namespace cub = hipcub;
#else
#include <cub/warp/warp_reduce.cuh>
#endif
