#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/device/device_scan.hpp>

namespace cub = hipcub;
#else
#include <cub/device/device_scan.cuh>
#endif
