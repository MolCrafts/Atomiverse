#pragma once

#ifdef ATV_GPU_HIP
#include <hipcub/hipcub.hpp>

namespace cub = hipcub;
#else
#include <cub/cub.cuh>
#endif
