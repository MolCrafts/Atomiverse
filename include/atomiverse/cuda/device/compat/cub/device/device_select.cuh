#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/device/device_select.hpp>

namespace cub = hipcub;
#else
#include <cub/device/device_select.cuh>
#endif
