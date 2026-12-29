#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/block/block_reduce.hpp>

namespace cub = hipcub;
#else
#include <cub/block/block_reduce.cuh>
#endif
