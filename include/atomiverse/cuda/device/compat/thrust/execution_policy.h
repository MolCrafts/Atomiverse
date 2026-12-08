#pragma once

#ifdef ATV_GPU_HIP
#include <thrust/execution_policy.h>
#include <thrust/system/hip/execution_policy.h>

namespace thrust { namespace cuda = hip; }
#else
#include <thrust/execution_policy.h>
#endif
