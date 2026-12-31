#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/block/block_scan.hpp>

namespace cub = hipcub;
#else
#include <cub/block/block_scan.cuh>
#endif
