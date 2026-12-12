#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/device/device_reduce.hpp>

namespace cub = hipcub;
#else
#include <cub/device/device_reduce.cuh>
#endif
