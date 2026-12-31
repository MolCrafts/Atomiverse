#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/device/device_radix_sort.hpp>

namespace cub = hipcub;
#else
#include <cub/device/device_radix_sort.cuh>
#endif
