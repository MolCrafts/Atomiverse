#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/block/block_radix_sort.hpp>

namespace cub = hipcub;
#else
#include <cub/block/block_radix_sort.cuh>
#endif
