#pragma once

#ifdef ATV_GPU_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups/reduce.h>
#endif
